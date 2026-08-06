"""Generates neural network training data by solving random poker situations.

For each sample:
  1. Random board (for the target street)
  2. Random ranges for both players
  3. Random pot size
  4. Solve with CFR via Resolving
  5. Save the RAW card-level result (board + ranges + CFVs + pot)

Turn/flop generation writes RAW, bucketing-agnostic batches:
  {street}_train_0001.raw.pt  — dict of card-level tensors (see RAW_KEYS)

Bucketization is a separate, cheap, repeatable step
(``bucketize_raw_prefix`` / ``scripts/bucketize_samples.py``) that projects raw
samples through the fitted global centroids into the tensors train.py reads:
  Inputs:  (2*BC + 1) — [P1_bucket_range, P2_bucket_range, pot_normalized]
  Targets: (2*BC)     — [P1_bucket_cfvs, P2_bucket_cfvs]  (normalized by pot)
  Mask:    (2*BC)     — valid bucket indicators
This keeps the expensive CFR solve decoupled from the bucketing scheme: change
the buckets (re-fit centroids, re-run bucketize) without re-solving.

(The auxiliary/preflop path, ``generate_aux_data_direct``, still writes bucketed
tensors directly — it uses 169 fixed hand types, which need no re-bucketization.)

Data accumulation:
  Each run creates new numbered batches; training loads and concatenates all.
  Valid data generated once and reused across runs.

Parallel generation:
  Use --workers N to generate data across N CPU cores.
  Each worker generates its own batch independently.
"""

import os
import sys
import glob
import time
import itertools
import random
import multiprocessing as mp
from typing import NamedTuple

import torch
import numpy as np
from tqdm import tqdm

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.cards.range_generator import RangeGenerator
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.nets.next_round_value import NextRoundValue
from deepstack.solver.bet_sizing import BetSizing

HC = card_tools.HAND_COUNT


def _next_batch_id(save_prefix: str, suffix: str = '.inputs.pt') -> int:
    """Find the next available batch number for a given prefix."""
    pattern = save_prefix + '_*' + suffix
    existing = glob.glob(pattern)
    if not existing:
        return 1
    ids = []
    for path in existing:
        basename = os.path.basename(path)
        prefix_base = os.path.basename(save_prefix)
        chunk = basename[len(prefix_base) + 1:].split('.')[0]
        try:
            ids.append(int(chunk))
        except ValueError:
            pass
    return max(ids, default=0) + 1


def count_existing_samples(save_prefix: str) -> int:
    """Count total samples across all batches for a prefix."""
    pattern = save_prefix + '_*.inputs.pt'
    total = 0
    for path in sorted(glob.glob(pattern)):
        t = torch.load(path, weights_only=True)
        total += t.shape[0]
    return total


# ---------------------------------------------------------------------------
# RAW samples (bucketing-agnostic source of truth).
# A raw batch file is a dict of card-level tensors; bucketization is a separate
# cheap offline step (scripts/bucketize_samples.py), so the expensive CFR solve
# never has to be repeated when the bucketing scheme changes.
# ---------------------------------------------------------------------------
RAW_KEYS = ('board', 'p1_range', 'p2_range', 'p1_cfv', 'p2_cfv', 'pot')


def count_existing_raw_samples(save_prefix: str) -> int:
    """Count total samples across all raw batches for a prefix."""
    total = 0
    for path in sorted(glob.glob(save_prefix + '_*.raw.pt')):
        d = torch.load(path, weights_only=True)
        total += int(d['pot'].shape[0])
    return total


def iter_raw_files(paths):
    """Yield (path, dict) for an explicit list of raw batch files, in order."""
    for path in paths:
        yield path, torch.load(path, weights_only=True)


def iter_raw_batches(save_prefix: str):
    """Yield (path, dict) for each raw batch file under a prefix, in order."""
    yield from iter_raw_files(sorted(glob.glob(save_prefix + '_*.raw.pt')))


# ---------------------------------------------------------------------------
# Train / valid split over the RAW files.
#
# There are no ``{street}_valid_*.raw.pt`` files and the pipeline never creates
# any: generation writes everything as ``{street}_train_*`` (one file per board
# for scripts/gen_turns_queue.py, numbered chunks for the older batched
# generator). The validation set is held out one step LATER, by
# deepstack/training/make_valid_split.py, which RENAMES the BUCKETIZED triples
# (.inputs/.targets/.mask) whose basenames are listed in the committed frozen
# file data/turn_work/{street}_valid_basenames.txt.
#
# So any tool that wants "the validation raw samples" has to reproduce that
# same basename match against the train files — globbing {street}_valid_*.raw.pt
# finds nothing on a correct corpus. This helper is that one match, shared by
# bench/abstraction_floor.py, deepstack/training/train.py (--raw) and
# scripts/inventory_raw.py so they cannot disagree about what "valid" means.
# ---------------------------------------------------------------------------


class RawSplit(NamedTuple):
    """Resolved raw train/valid file lists plus how they were resolved.

    ``train``/``valid`` are sorted absolute-or-relative paths as globbed.
    The remaining fields exist so callers can report (never silently swallow)
    the two degenerate cases: no frozen list at all, and listed basenames that
    have no raw file.
    """

    train: list
    valid: list
    frozen_list_path: str
    listed: int          # basenames in the frozen list (0 when it is absent)
    missing: int         # listed basenames with no matching raw file
    legacy_valid: int    # {street}_valid_*.raw.pt actually present on disk

    @property
    def has_frozen_list(self) -> bool:
        return self.listed > 0 or os.path.exists(self.frozen_list_path)

    def describe(self) -> str:
        """One line (or three) saying exactly how this split was resolved."""
        if not self.has_frozen_list:
            return (f'no frozen valid list at {self.frozen_list_path} — '
                    f'treating all {len(self.train)} raw files as TRAIN, '
                    f'validation split is empty')
        lines = [f'split from {self.frozen_list_path}: {len(self.train)} train '
                 f'/ {len(self.valid)} valid raw files '
                 f'({self.listed} basenames listed)']
        if self.missing:
            lines.append(f'  {self.missing} listed basename(s) have no raw file '
                         f'(expected while the corpus is partially restored)')
        if self.legacy_valid:
            lines.append(f'  {self.legacy_valid} legacy {{street}}_valid_*.raw.pt '
                         f'file(s) found on disk and INCLUDED in valid — the '
                         f'valid set is then not exactly the frozen list, so '
                         f'numbers are not comparable to runs without them')
        return '\n'.join(lines)


def frozen_valid_list_path(street_name: str, list_dir: str = None) -> str:
    """Path of the committed frozen validation-basename list for a street."""
    if list_dir is None:
        list_dir = settings.valid_basenames_directory
    return os.path.join(list_dir, f'{street_name}_valid_basenames.txt')


def resolve_raw_split(data_dir: str, street_name: str,
                      list_dir: str = None) -> RawSplit:
    """Split ``{street}_train_*.raw.pt`` into (train, valid) by frozen basenames.

    Mirrors make_valid_split.py exactly: a raw file belongs to the validation
    split when its basename stem — the filename with the ``{street}_train_``
    prefix and the ``.raw.pt`` suffix removed — appears verbatim in the frozen
    list. Exact stem matching is deliberate: it is what make_valid_split does
    to the bucketized triples, so this reports the split that really exists on
    disk (including, for a board whose stem is listed but that also has extra
    pass files ``{stem}_1.raw.pt``, the resulting genuine train/valid board
    overlap — which scripts/inventory_raw.py is there to surface).

    Missing frozen list -> everything is train and ``valid`` is empty; callers
    must report that (see ``RawSplit.describe``) rather than silently training
    or benching against nothing.
    """
    frozen_path = frozen_valid_list_path(street_name, list_dir)
    train_files = sorted(glob.glob(
        os.path.join(data_dir, f'{street_name}_train_*.raw.pt')))
    # Legacy corpora may still have real {street}_valid_*.raw.pt files. Keep
    # them (dropping data silently is its own trap) but count them so the
    # caller can say the valid set is no longer exactly the frozen list.
    legacy_valid = sorted(glob.glob(
        os.path.join(data_dir, f'{street_name}_valid_*.raw.pt')))

    if not os.path.exists(frozen_path):
        return RawSplit(train=train_files, valid=list(legacy_valid),
                        frozen_list_path=frozen_path, listed=0, missing=0,
                        legacy_valid=len(legacy_valid))

    with open(frozen_path) as handle:
        listed = {line.strip() for line in handle if line.strip()}

    prefix = f'{street_name}_train_'
    train, valid, matched = [], list(legacy_valid), set()
    for path in train_files:
        stem = os.path.basename(path)[len(prefix):-len('.raw.pt')]
        if stem in listed:
            valid.append(path)
            matched.add(stem)
        else:
            train.append(path)

    return RawSplit(train=train, valid=sorted(valid),
                    frozen_list_path=frozen_path, listed=len(listed),
                    missing=len(listed - matched),
                    legacy_valid=len(legacy_valid))


def _bucketize_one_file(path: str, bucket_count: int, force: bool = False,
                        verbose: bool = True,
                        conv: 'BucketConversion' = None) -> int:
    """Bucketize ONE raw batch file into adjacent .inputs/.targets/.mask.

    Pure per-file function — safe to call from a worker pool. Returns 1 if
    the file was processed, 0 if skipped (already done). If ``conv`` is None
    a fresh BucketConversion is created (cheap, but pass one in to reuse).
    """
    bc = bucket_count
    target_size = bc * settings.player_count
    input_size = target_size + 1
    dev = settings.device
    if conv is None:
        conv = BucketConversion(bucket_count=bc)

    base = path[:-len('.raw.pt')]
    if os.path.exists(base + '.inputs.pt') and not force:
        if verbose:
            print(f'  skip (exists): {os.path.basename(base)}.inputs.pt')
        return 0
    # Leakage guard: raw files are named {street}_train_<...>.raw.pt, but
    # make_valid_split RENAMES a board's bucketized triple to
    # {street}_valid_<...>. Re-bucketizing would then re-create the train copy
    # (its {street}_train_*.inputs.pt is gone) -> the board ends up in BOTH
    # train and valid. Skip if this board is already held out as valid.
    # Street-agnostic: filenames start with the street prefix, so the first
    # '_train_' is always the split marker.
    valid_base = os.path.join(
        os.path.dirname(base),
        os.path.basename(base).replace('_train_', '_valid_', 1))
    if valid_base != base and os.path.exists(valid_base + '.inputs.pt') and not force:
        if verbose:
            print(f'  skip (held out as valid): {os.path.basename(base)}')
        return 0

    d = torch.load(path, weights_only=True)
    n = int(d['pot'].shape[0])
    boards = d['board']
    p1r = d['p1_range'].to(dev, settings.dtype)
    p2r = d['p2_range'].to(dev, settings.dtype)
    p1c = d['p1_cfv'].to(dev, settings.dtype)
    p2c = d['p2_cfv'].to(dev, settings.dtype)
    pots = d['pot'].to(dev, settings.dtype)

    inputs = torch.zeros(n, input_size, dtype=settings.dtype, device=dev)
    targets = torch.zeros(n, target_size, dtype=settings.dtype, device=dev)
    masks = torch.zeros(n, target_size, dtype=settings.dtype, device=dev)

    # Group sample indices by canonical board (one set_board + matmul each).
    groups: dict[tuple, list[int]] = {}
    reps: dict[tuple, torch.Tensor] = {}
    for i in range(n):
        b = card_tools.canonicalize_board(boards[i])
        key = card_tools.board_to_key(b)
        groups.setdefault(key, []).append(i)
        reps.setdefault(key, b)

    for key, idx in groups.items():
        conv.set_board(reps[key])
        sel = torch.tensor(idx, dtype=torch.long, device=dev)
        pot_sel = pots[sel].clamp(min=1.0).unsqueeze(1)

        inputs[sel, :bc] = conv.card_range_to_bucket_range(p1r[sel])
        inputs[sel, bc:2 * bc] = conv.card_range_to_bucket_range(p2r[sel])
        inputs[sel, -1] = pots[sel] / settings.stack

        targets[sel, :bc] = conv.card_value_to_bucket_value(
            p1c[sel] / pot_sel, p1r[sel])
        targets[sel, bc:2 * bc] = conv.card_value_to_bucket_value(
            p2c[sel] / pot_sel, p2r[sel])

        mask = conv.get_possible_bucket_mask().repeat(settings.player_count)
        masks[sel] = mask

    torch.save(inputs.cpu(), base + '.inputs.pt')
    torch.save(targets.cpu(), base + '.targets.pt')
    torch.save(masks.cpu(), base + '.mask.pt')
    if verbose:
        print(f'  bucketized {os.path.basename(path)} → {n} samples '
              f'({len(groups)} distinct boards)', flush=True)
    return 1


# --- worker-pool plumbing -----------------------------------------------------
# `BucketConversion` reads centroids from disk on construction (small, cached),
# but we still build ONE per worker via the pool's initializer to avoid
# repeating that setup per file.
_WORKER_CONV = None


def _bucketize_worker_init(bucket_count: int):
    global _WORKER_CONV
    _WORKER_CONV = BucketConversion(bucket_count=bucket_count)


def _bucketize_worker(args):
    path, bucket_count, force, verbose = args
    return _bucketize_one_file(path, bucket_count, force=force,
                               verbose=verbose, conv=_WORKER_CONV)


def bucketize_raw_prefix(save_prefix: str, bucket_count: int = None,
                         force: bool = False, verbose: bool = True,
                         workers: int = 1) -> int:
    """Convert all raw batches under a prefix into trainable (input,target,mask).

    Produces ``{prefix}_{id}.inputs.pt/.targets.pt/.mask.pt`` next to each
    ``{prefix}_{id}.raw.pt`` — exactly the format ``train.py`` loads. This is
    the cheap, repeatable step: change the bucketing (re-fit centroids) and
    re-run this without re-solving anything. Samples are grouped by board so
    the conversion is a single batched matmul per distinct board.

    ``workers`` controls parallelism over files (each file is independent).
    workers=1 keeps the legacy single-process behavior. workers>1 spawns a
    ProcessPoolExecutor; per-worker output is identical to single-process
    (each worker calls the same pure ``_bucketize_one_file``).

    Returns the number of raw batch files processed (excluding skips).
    """
    bc = bucket_count or settings.bucket_count
    paths = sorted(glob.glob(save_prefix + '_*.raw.pt'))
    if not paths:
        return 0

    if workers <= 1:
        conv = BucketConversion(bucket_count=bc)
        return sum(_bucketize_one_file(p, bc, force=force,
                                        verbose=verbose, conv=conv)
                   for p in paths)

    from concurrent.futures import ProcessPoolExecutor
    args_iter = [(p, bc, force, verbose) for p in paths]
    # spawn, not fork: the parent has already imported torch (and may have
    # initialized CUDA/OpenMP threads) — forked workers deadlock on Linux.
    # Workers are pure-CPU matmuls; keep them off the GPU.
    saved_env = {name: os.environ.get(name)
                 for name in ('DEEPSTACK_DEVICE', 'DEEPSTACK_BUCKET_SCHEME')}
    os.environ['DEEPSTACK_DEVICE'] = 'cpu'
    # A spawned worker re-imports settings from scratch, so it would read the
    # DEFAULT bucket scheme however the parent was configured — silently
    # bucketizing the corpus under a different assignment than requested.
    os.environ['DEEPSTACK_BUCKET_SCHEME'] = settings.bucket_scheme
    try:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=mp.get_context('spawn'),
                                 initializer=_bucketize_worker_init,
                                 initargs=(bc,)) as ex:
            results = list(ex.map(_bucketize_worker, args_iter))
    finally:
        for name, value in saved_env.items():
            if value is not None:
                os.environ[name] = value
            else:
                os.environ.pop(name, None)
    return sum(results)


def load_all_batches(save_prefix: str, device: torch.device = None,
                     ones_mask: bool = False):
    """Load and concatenate all batch files for a prefix.

    Returns (inputs, targets, masks) tensors, or None if no files found.

    Concatenation is streaming: rows are copied file-by-file into
    preallocated tensors, so peak RAM is the final dataset plus one batch
    file. A naive torch.cat holds pieces + result simultaneously — for a
    multi-million-sample flop set that transient alone is tens of GB.

    ones_mask: skip reading the mask files and return an EXPANDED all-ones
    view instead. Under a full-coverage bucket scheme every board populates
    every bucket, so the stored mask is constant 1 and holding it costs a
    third of the dataset for no information — 15.6 GiB of a 46.9 GiB turn
    corpus. The expanded view allocates nothing; indexing it per mini-batch
    materialises only that batch. Verify the assumption before enabling it.
    """
    pattern = save_prefix + '_*.inputs.pt'
    batch_files = sorted(glob.glob(pattern))
    if not batch_files:
        return None
    bases = [p[:-len('.inputs.pt')] for p in batch_files]

    # Pass 1: row counts (re-reads inputs only; cheap on NVMe vs 2x RAM).
    counts = []
    in_cols = None
    for base in bases:
        t = torch.load(base + '.inputs.pt', weights_only=True)
        counts.append(t.shape[0])
        in_cols = t.shape[1]
        in_dtype = t.dtype
        del t
    total = sum(counts)
    probe_t = torch.load(bases[0] + '.targets.pt', weights_only=True)
    probe_m = torch.load(bases[0] + '.mask.pt', weights_only=True)
    inputs = torch.empty(total, in_cols, dtype=in_dtype)
    targets = torch.empty(total, probe_t.shape[1], dtype=probe_t.dtype)
    if ones_mask:
        masks = torch.ones(1, probe_m.shape[1],
                           dtype=probe_m.dtype).expand(total, -1)
    else:
        masks = torch.empty(total, probe_m.shape[1], dtype=probe_m.dtype)
    del probe_t, probe_m

    row = 0
    for base, n in zip(bases, counts):
        inputs[row:row + n] = torch.load(base + '.inputs.pt', weights_only=True)
        targets[row:row + n] = torch.load(base + '.targets.pt', weights_only=True)
        if not ones_mask:
            masks[row:row + n] = torch.load(base + '.mask.pt', weights_only=True)
        row += n

    if device:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if not ones_mask:
            masks = masks.to(device)

    print(f'  Loaded {len(batch_files)} batch(es), {inputs.shape[0]} samples total '
          f'from {os.path.basename(save_prefix)}_*')
    return inputs, targets, masks


_verbose = False


def set_verbose(enabled: bool):
    """Enable/disable detailed per-sample logging."""
    global _verbose
    _verbose = enabled


def _log(msg: str):
    """Print a log message if verbose mode is on."""
    if _verbose:
        print(msg, flush=True)


def _fmt_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
    if seconds < 60:
        return f'{seconds:.0f}s'
    elif seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f'{m}m{s:02d}s'
    else:
        h, remainder = divmod(int(seconds), 3600)
        m, s = divmod(remainder, 60)
        return f'{h}h{m:02d}m'


_ALL_BOARDS_CACHE: dict[int, list[tuple[int, ...]]] = {}


def _all_unique_boards_for_street(street: int) -> list[tuple[int, ...]]:
    """Return all canonical public boards for a street."""
    cached = _ALL_BOARDS_CACHE.get(street)
    if cached is not None:
        return cached

    num_cards = settings.board_cards_cumulative[street]
    if num_cards == 0:
        boards = [tuple()]
    else:
        boards = list(itertools.combinations(range(settings.card_count), num_cards))
    _ALL_BOARDS_CACHE[street] = boards
    return boards


class _BoardSampler:
    """Board sampler with optional stratified coverage and worker sharding."""

    def __init__(self, street: int, mode: str = 'random',
                 shard_index: int = 0, shard_count: int = 1,
                 shuffle_each_cycle: bool = True, seed: int | None = None,
                 fixed_board: torch.Tensor | None = None):
        self.street = street
        self.mode = mode
        self.shard_index = max(0, int(shard_index))
        self.shard_count = max(1, int(shard_count))
        self.shuffle_each_cycle = shuffle_each_cycle
        self.seed = int(seed if seed is not None else torch.randint(0, 2**31 - 1, (1,)).item())
        self._rng = random.Random(self.seed)
        self.fixed_board = (card_tools.canonicalize_board(fixed_board)
                            if fixed_board is not None else None)

        if mode == 'stratified':
            all_boards = _all_unique_boards_for_street(street)
            self._indices = list(range(self.shard_index, len(all_boards), self.shard_count))
            self._boards = all_boards
            self._cursor = 0
            self._cycle = 0
            if self.shuffle_each_cycle:
                self._rng.shuffle(self._indices)
        else:
            self._boards = None
            self._indices = None
            self._cursor = 0
            self._cycle = 0

    def next_board(self) -> torch.Tensor:
        if self.fixed_board is not None:
            return self.fixed_board.clone()

        if self.mode != 'stratified':
            return generate_random_board(self.street)

        if not self._indices:
            return generate_random_board(self.street)

        if self._cursor >= len(self._indices):
            self._cursor = 0
            self._cycle += 1
            if self.shuffle_each_cycle:
                self._rng.shuffle(self._indices)

        board_idx = self._indices[self._cursor]
        self._cursor += 1
        return torch.tensor(self._boards[board_idx], dtype=torch.long)


def generate_random_board(street: int) -> torch.Tensor:
    """Generate a random board for the given street.

    Args:
        street: target street (FLOP=1, TURN=2, RIVER=3).
    Returns:
        int64 tensor of board cards.
    """
    num_cards = settings.board_cards_cumulative[street]
    if num_cards == 0:
        return torch.tensor([], dtype=torch.long)

    used = set()
    cards = []
    while len(cards) < num_cards:
        c = torch.randint(0, settings.card_count, (1,)).item()
        if c not in used:
            used.add(c)
            cards.append(c)
    return card_tools.canonicalize_board(torch.tensor(cards, dtype=torch.long))


# Paper (Supplement footnote 1): pot size distribution designed to
# approximate observed pot sizes from older HUNL programs.
# Upper bounds are exclusive (randint convention) except the last
# interval [6000, 19950] which is closed — hence 19951.
_POT_INTERVALS = [
    (100, 200),
    (200, 400),
    (400, 2000),
    (2000, 6000),
    (6000, 19951),
]


def _sample_pot_sizes(n: int, min_pot: int = 0, max_pot: int = 0) -> torch.Tensor:
    """Sample pot sizes using the paper's custom distribution.

    Uniformly selects an interval from _POT_INTERVALS, then uniformly
    samples an integer from within the chosen interval.

    If min_pot/max_pot are set, only intervals (or parts of intervals)
    within [min_pot, max_pot] are used.
    """
    # Filter and clip intervals to [min_pot, max_pot]
    if min_pot > 0 or max_pot > 0:
        lo_bound = min_pot if min_pot > 0 else 0
        hi_bound = max_pot if max_pot > 0 else 999999
        filtered = []
        for lo, hi in _POT_INTERVALS:
            clipped_lo = max(lo, lo_bound)
            clipped_hi = min(hi, hi_bound + 1)  # hi is exclusive
            if clipped_lo < clipped_hi:
                filtered.append((clipped_lo, clipped_hi))
        if not filtered:
            raise ValueError(f'No pot intervals in range [{lo_bound}, {hi_bound}]')
        intervals = filtered
    else:
        intervals = _POT_INTERVALS

    interval_idx = torch.randint(0, len(intervals), (n,))
    result = torch.zeros(n, dtype=settings.dtype)
    for i in range(n):
        lo, hi = intervals[interval_idx[i].item()]
        result[i] = float(torch.randint(lo, hi, (1,)).item())
    return result


def stratified_pot_sizes(n: int, lo: int = 1, hi: int = None,
                         shuffle: bool = True) -> torch.Tensor:
    """Stratified-uniform pot sizes: split [lo, hi] into n equal bins and draw
    one random integer pot per bin, so the n samples cover the pot range evenly.

    With n=60 over [1, 20000] this is one sample per ~333-chip step. Returned
    shuffled (so parallel workers each get a mix of pot sizes, balancing tree
    sizes / RAM), but the *set* of pots still tiles the whole range.
    """
    hi = int(hi if hi is not None else settings.stack)
    lo = max(1, int(lo))
    if n <= 0:
        return torch.zeros(0, dtype=settings.dtype)
    edges = torch.linspace(float(lo), float(hi + 1), n + 1)  # hi inclusive
    u = torch.rand(n)
    pots = edges[:-1] + u * (edges[1:] - edges[:-1])
    pots = pots.floor().clamp(lo, hi).to(settings.dtype)
    if shuffle and n > 1:
        pots = pots[torch.randperm(n)]
    return pots


def generate_data(street: int, data_count: int, save_prefix: str,
                  raw_nn=None, batch_board_size: int = 1,
                  batch_id: int = None, worker_tag: str = '',
                  bucket_count: int = None,
                  board_sampling: str = 'random',
                  worker_id: int = 0,
                  worker_count: int = 1,
                  shuffle_boards: bool = True,
                  seed: int | None = None,
                  force_hand_level: bool = False,
                  linear_averaging: bool = False,
                  use_native: bool = False,
                  save_interval: int = 0,
                  min_pot: int = 0,
                  max_pot: int = 0,
                  fixed_board: torch.Tensor | None = None,
                  pot_mode: str = 'paper',
                  pot_schedule: torch.Tensor | None = None):
    """Generate training data for a given street.

    Pot sizes: ``pot_mode='paper'`` uses the paper's 5-interval distribution;
    ``pot_mode='stratified'`` covers [min_pot or 1, max_pot or stack] evenly
    across ``data_count`` samples (one random pot per equal bin). For parallel
    runs the orchestrator passes an explicit ``pot_schedule`` slice so coverage
    spans all workers.

    Args:
        street: which street to generate data for.
        data_count: total number of samples to generate.
        save_prefix: path prefix for saving files (.inputs.pt, .targets.pt, .mask.pt).
        raw_nn: optional ValueNn for the NEXT street (wrapped into NextRoundValue
                per board). Needed for depth-limited streets (flop needs turn NN).
        batch_board_size: number of samples per board (each board is expensive to set up).
        batch_id: explicit batch number (auto-assigned if None).
        worker_tag: prefix for log messages (e.g. '[W03]') in parallel mode.
        bucket_count: override default bucket count (e.g. 169 for auxiliary network).
    """
    os.makedirs(os.path.dirname(save_prefix) or '.', exist_ok=True)
    num_board_cards = settings.board_cards_cumulative[street]

    # Paper: "solved using 1,000 iterations of CFR+ with only betting
    # actions fold, call, a pot-sized bet, and all-in"
    data_gen_sizing = BetSizing([1.0])

    range_generator = RangeGenerator()

    # Progressive save: save every save_interval samples to avoid data loss.
    # When save_interval > 0, each chunk is saved as a separate batch file.
    # We store RAW card-level data (board + ranges + CFVs + pot), which is
    # bucketing-agnostic. The cheap bucketization step
    # (scripts/bucketize_samples.py) turns it into trainable tensors, so the
    # expensive CFR solve never has to be repeated when the bucketing changes.
    chunk_size = save_interval if save_interval > 0 else data_count
    all_board = torch.zeros(chunk_size, num_board_cards, dtype=torch.long)
    all_p1_range = torch.zeros(chunk_size, HC, dtype=settings.dtype)
    all_p2_range = torch.zeros(chunk_size, HC, dtype=settings.dtype)
    all_p1_cfv = torch.zeros(chunk_size, HC, dtype=settings.dtype)
    all_p2_cfv = torch.zeros(chunk_size, HC, dtype=settings.dtype)
    all_pot = torch.zeros(chunk_size, dtype=settings.dtype)

    street_names = {
        settings.PREFLOP: 'preflop', settings.FLOP: 'flop',
        settings.TURN: 'turn', settings.RIVER: 'river',
    }
    street_label = street_names.get(street, f'street_{street}')
    cfr_iters = settings.cfr_iters.get(street, 1000)

    use_tqdm = not worker_tag
    tag = f'{worker_tag} ' if worker_tag else ''

    sample_idx = 0       # total samples generated so far
    chunk_idx = 0        # position within current chunk
    next_batch_id = batch_id if batch_id is not None else _next_batch_id(save_prefix, '.raw.pt')
    total_saved = 0

    def _save_chunk():
        nonlocal chunk_idx, next_batch_id, total_saved
        if chunk_idx == 0:
            return
        suffix = f'_{next_batch_id:04d}'
        torch.save({
            'board': all_board[:chunk_idx].clone(),
            'p1_range': all_p1_range[:chunk_idx].clone(),
            'p2_range': all_p2_range[:chunk_idx].clone(),
            'p1_cfv': all_p1_cfv[:chunk_idx].clone(),
            'p2_cfv': all_p2_cfv[:chunk_idx].clone(),
            'pot': all_pot[:chunk_idx].clone(),
        }, save_prefix + suffix + '.raw.pt')
        total_saved += chunk_idx
        print(f'{tag}Saved {chunk_idx} raw samples → '
              f'{os.path.basename(save_prefix)}{suffix}.raw.pt '
              f'({total_saved}/{data_count} total)', flush=True)
        next_batch_id += 1
        chunk_idx = 0

    pbar = tqdm(total=data_count, desc=f'{tag}Generating {street_label}') \
        if use_tqdm else None
    gen_start = time.time()
    board_sampler = _BoardSampler(
        street=street,
        mode=board_sampling,
        shard_index=worker_id,
        shard_count=worker_count,
        shuffle_each_cycle=shuffle_boards,
        seed=seed,
        fixed_board=fixed_board,
    )

    # Resolve the pot schedule for this generate_data call (one entry per sample).
    if pot_schedule is not None:
        pot_schedule = torch.as_tensor(pot_schedule, dtype=settings.dtype)
    elif pot_mode == 'stratified':
        lo = min_pot if min_pot > 0 else 1
        hi = max_pot if max_pot > 0 else settings.stack
        pot_schedule = stratified_pot_sizes(data_count, lo=lo, hi=hi)

    while sample_idx < data_count:
        board = board_sampler.next_board()
        board_str = ' '.join(card_tools.card_to_string(c.item()) for c in board) \
            if board.numel() > 0 else '(empty)'

        t_board = time.time()
        _log(f'{tag}[{sample_idx+1}/{data_count}] Board: {board_str} — setting up...')

        range_generator.set_board(board)

        nn_value = None
        if raw_nn is not None:
            t_nn = time.time()
            nn_value = NextRoundValue(raw_nn, board)
            _log(f'{tag}  NextRoundValue init: {time.time()-t_nn:.1f}s')

        _log(f'{tag}  Board setup: {time.time()-t_board:.1f}s')

        samples_this_board = min(batch_board_size, data_count - sample_idx)

        ranges_batch = torch.zeros(
            settings.player_count, samples_this_board, HC,
            dtype=settings.dtype, device=settings.device)
        for p in range(settings.player_count):
            range_generator.generate_range(ranges_batch[p])

        if pot_schedule is not None:
            pot_sizes = pot_schedule[sample_idx:sample_idx + samples_this_board]
        else:
            pot_sizes = _sample_pot_sizes(samples_this_board, min_pot=min_pot, max_pot=max_pot)

        for i in range(samples_this_board):
            pot = pot_sizes[i].item()
            p1_range = ranges_batch[0, i]
            p2_range = ranges_batch[1, i]

            node = Node()
            node.board = card_tools.canonicalize_board(board)
            node.street = street
            # Training targets are generated at the *start* of a street.
            # Preflop: dealer / SB (P1) acts first.  Later streets: BB (P2).
            node.current_player = Players.P1 if street == settings.PREFLOP else Players.P2
            node.bets = [pot, pot]
            node.num_actions_this_round = 0

            t_solve = time.time()
            _log(f'{tag}  Solving sample {sample_idx+1} (pot={pot:.0f}, '
                 f'{cfr_iters} CFR iters)...')

            resolving = Resolving(force_hand_level=force_hand_level,
                                  linear_averaging=linear_averaging,
                                  use_native=use_native)
            try:
                resolving.resolve_first_node(node, p1_range, p2_range,
                                             nn_value=nn_value,
                                             bet_sizing=data_gen_sizing)
                cfvs = resolving.get_root_cfv_both_players()  # (2, HC)
            except Exception as e:
                print(f'\nWarning: resolve failed for sample {sample_idx}: {e}')
                continue

            solve_time = time.time() - t_solve
            elapsed_total = time.time() - gen_start
            avg_per_sample = elapsed_total / (sample_idx + 1) if sample_idx > 0 \
                else solve_time
            remaining = avg_per_sample * (data_count - sample_idx - 1)
            _log(f'{tag}  Solved in {solve_time:.1f}s | '
                 f'elapsed: {_fmt_time(elapsed_total)} | '
                 f'ETA: {_fmt_time(remaining)}')

            # Store RAW card-level data (chips for CFVs/pot). Bucketization and
            # pot-normalization happen later in scripts/bucketize_samples.py.
            all_board[chunk_idx] = node.board.to(torch.long).cpu()
            all_p1_range[chunk_idx] = p1_range.detach().to('cpu', settings.dtype)
            all_p2_range[chunk_idx] = p2_range.detach().to('cpu', settings.dtype)
            all_p1_cfv[chunk_idx] = cfvs[0].detach().to('cpu', settings.dtype)
            all_p2_cfv[chunk_idx] = cfvs[1].detach().to('cpu', settings.dtype)
            all_pot[chunk_idx] = float(pot)

            sample_idx += 1
            chunk_idx += 1
            if pbar:
                pbar.update(1)
            elif (sample_idx % max(1, data_count // 10) == 0 or
                  sample_idx == data_count):
                elapsed = time.time() - gen_start
                print(f'{tag}{sample_idx}/{data_count} samples '
                      f'({_fmt_time(elapsed)} elapsed)', flush=True)

            # Progressive save: flush chunk when full
            if save_interval > 0 and chunk_idx >= chunk_size:
                _save_chunk()

    if pbar:
        pbar.close()

    # Save any remaining samples in the last chunk
    _save_chunk()


def paper_balanced_pots(samples_per_interval: int = 12,
                        intervals=None) -> torch.Tensor:
    """Paper's pot intervals, drawing EXACTLY `samples_per_interval` *distinct*
    integers from each interval (sampled without replacement, so no two samples
    in the same interval share a pot; all 5 intervals are covered equally per
    board, vs the paper's random 1-of-5 choice which varies per draw).

    Default 12 per interval over the 5 paper intervals -> 60 distinct pots/board.
    (If samples_per_interval exceeds an interval's width — smallest is 100 — it
    falls back to sampling with replacement for that interval.)
    """
    intervals = intervals or _POT_INTERVALS
    pots = []
    for lo, hi in intervals:
        width = hi - lo
        if samples_per_interval <= width:
            # distinct integers in [lo, hi) — no duplicate pots within an interval
            offs = torch.randperm(width)[:samples_per_interval]
        else:
            # more samples requested than distinct values: fall back to replacement
            offs = torch.randint(0, width, (samples_per_interval,))
        pots.extend(float(lo + int(o)) for o in offs.tolist())
    pots_t = torch.tensor(pots, dtype=settings.dtype)
    # Shuffle the per-board solve order across intervals. The smallest-pot
    # samples build by far the largest trees (most RAM, slowest solves); if
    # left in interval order every parallel worker would start on the smallest
    # interval at once and spike RAM in lockstep. Shuffling desynchronizes peak
    # memory across workers and makes an interrupted board cover all intervals
    # instead of only the smallest. (All 5 paper intervals are still present.)
    return pots_t[torch.randperm(pots_t.numel())]


def generate_board_raw(board: torch.Tensor, samples_per_interval: int = 12,
                       force_hand_level: bool = True,
                       linear_averaging: bool = False,
                       use_native: bool = True, raw_nn=None,
                       tag: str = '', progress: bool = True) -> dict:
    """Solve all samples for ONE board and return a raw card-level dict.

    Pots use `paper_balanced_pots` (12 per paper interval by default = 60
    samples). Single-threaded by design: parallelism is across boards (one
    worker per board). Returns {board, p1_range, p2_range, p1_cfv, p2_cfv, pot}
    with one row per successfully solved sample.
    """
    board = card_tools.canonicalize_board(board)
    street = card_tools.board_to_street(board)
    data_gen_sizing = BetSizing([1.0])

    range_generator = RangeGenerator()
    range_generator.set_board(board)
    nn_value = NextRoundValue(raw_nn, board) if raw_nn is not None else None

    pots = paper_balanced_pots(samples_per_interval)
    n = pots.shape[0]

    ranges_batch = torch.zeros(settings.player_count, n, HC,
                               dtype=settings.dtype, device=settings.device)
    for p in range(settings.player_count):
        range_generator.generate_range(ranges_batch[p])

    nbc = board.numel()
    out = {
        'board': torch.zeros(n, nbc, dtype=torch.long),
        'p1_range': torch.zeros(n, HC, dtype=settings.dtype),
        'p2_range': torch.zeros(n, HC, dtype=settings.dtype),
        'p1_cfv': torch.zeros(n, HC, dtype=settings.dtype),
        'p2_cfv': torch.zeros(n, HC, dtype=settings.dtype),
        'pot': torch.zeros(n, dtype=settings.dtype),
    }

    w = 0
    t_board = time.time()
    for i in range(n):
        pot = pots[i].item()
        p1_range, p2_range = ranges_batch[0, i], ranges_batch[1, i]
        node = Node()
        node.board = board
        node.street = street
        node.current_player = Players.P1 if street == settings.PREFLOP else Players.P2
        node.bets = [pot, pot]
        node.num_actions_this_round = 0
        resolving = Resolving(force_hand_level=force_hand_level,
                              linear_averaging=linear_averaging,
                              use_native=use_native)
        t_s = time.time()
        try:
            resolving.resolve_first_node(node, p1_range, p2_range,
                                         nn_value=nn_value,
                                         bet_sizing=data_gen_sizing)
            cfvs = resolving.get_root_cfv_both_players()
        except Exception as e:
            print(f'Warning: resolve failed for {card_tools.cards_to_string(board)} '
                  f'(pot={pot:.0f}): {e}', flush=True)
            continue
        if progress:
            print(f'  [{tag or card_tools.cards_to_string(board)}] '
                  f'sample {i + 1}/{n} (pot={pot:.0f}) {time.time() - t_s:.0f}s '
                  f'| board elapsed {time.time() - t_board:.0f}s', flush=True)
        out['board'][w] = board.to(torch.long).cpu()
        out['p1_range'][w] = p1_range.detach().to('cpu', settings.dtype)
        out['p2_range'][w] = p2_range.detach().to('cpu', settings.dtype)
        out['p1_cfv'][w] = cfvs[0].detach().to('cpu', settings.dtype)
        out['p2_cfv'][w] = cfvs[1].detach().to('cpu', settings.dtype)
        out['pot'][w] = float(pot)
        w += 1

    if w < n:
        out = {k: v[:w] for k, v in out.items()}
    return out


def generate_aux_data_direct(data_count: int, save_prefix: str,
                             flop_nn,
                             batch_id: int = None,
                             worker_tag: str = ''):
    """Generate auxiliary (preflop) training data by directly averaging flop NN.

    Paper (Supplement): auxiliary network targets are the expected output of
    the flop network averaged over all C(52,3)=22100 possible flops.  No CFR
    solve is performed — just a forward pass through NextRoundValue.

    Args:
        data_count: number of samples to generate.
        save_prefix: path prefix for saving .inputs.pt / .targets.pt / .mask.pt.
        flop_nn: a ValueNn instance for the flop network.
        batch_id: explicit batch number (auto-assigned if None).
        worker_tag: prefix for log messages in parallel mode.
    """
    bc = settings.aux_bucket_count  # 169
    target_size = bc * settings.player_count
    input_size = target_size + 1

    os.makedirs(os.path.dirname(save_prefix) or '.', exist_ok=True)

    tag = f'{worker_tag} ' if worker_tag else ''

    print(f'{tag}Initialising NextRoundValue over all flops (preflop → flop)...',
          flush=True)
    empty_board = torch.tensor([], dtype=torch.long)
    nrv = NextRoundValue(flop_nn, empty_board)
    print(f'{tag}  {nrv.board_count} flop boards ready.', flush=True)

    range_generator = RangeGenerator()
    range_generator.set_board(empty_board)

    bucket_conversion = BucketConversion(bucket_count=bc)
    bucket_conversion.set_board(empty_board)
    bucket_mask = bucket_conversion.get_possible_bucket_mask()
    full_mask = bucket_mask.repeat(settings.player_count)

    all_inputs = torch.zeros(data_count, input_size, dtype=settings.dtype)
    all_targets = torch.zeros(data_count, target_size, dtype=settings.dtype)
    all_masks = torch.zeros(data_count, target_size, dtype=settings.dtype)

    ranges_buf = torch.zeros(
        settings.player_count, 1, HC,
        dtype=settings.dtype, device=settings.device)

    gen_start = time.time()
    use_tqdm = not worker_tag
    pbar = tqdm(total=data_count, desc=f'{tag}Generating aux (direct)') \
        if use_tqdm else None

    for idx in range(data_count):
        for p in range(settings.player_count):
            range_generator.generate_range(ranges_buf[p])

        p1_range = ranges_buf[0, 0]
        p2_range = ranges_buf[1, 0]
        pot = _sample_pot_sizes(1).item()

        ranges_2p = torch.stack([p1_range, p2_range], dim=0)  # (2, HC)
        cfvs = nrv.get_value(ranges_2p, empty_board, pot)     # (2, HC)

        cfvs_normalized = cfvs

        p1_bucket_range = bucket_conversion.card_range_to_bucket_range(
            p1_range.unsqueeze(0))
        p2_bucket_range = bucket_conversion.card_range_to_bucket_range(
            p2_range.unsqueeze(0))

        all_inputs[idx, :bc] = p1_bucket_range.squeeze(0)
        all_inputs[idx, bc:2*bc] = p2_bucket_range.squeeze(0)
        all_inputs[idx, -1] = pot / settings.stack

        p1_bucket_cfv = bucket_conversion.card_value_to_bucket_value(
            cfvs_normalized[0].unsqueeze(0), p1_range.unsqueeze(0))
        p2_bucket_cfv = bucket_conversion.card_value_to_bucket_value(
            cfvs_normalized[1].unsqueeze(0), p2_range.unsqueeze(0))

        all_targets[idx, :bc] = p1_bucket_cfv.squeeze(0)
        all_targets[idx, bc:2*bc] = p2_bucket_cfv.squeeze(0)
        all_masks[idx] = full_mask

        if pbar:
            pbar.update(1)
        elif (idx + 1) % max(1, data_count // 10) == 0 or idx + 1 == data_count:
            elapsed = time.time() - gen_start
            print(f'{tag}{idx+1}/{data_count} samples '
                  f'({_fmt_time(elapsed)} elapsed)', flush=True)

    if pbar:
        pbar.close()

    if batch_id is None:
        batch_id = _next_batch_id(save_prefix)
    suffix = f'_{batch_id:04d}'
    torch.save(all_inputs, save_prefix + suffix + '.inputs.pt')
    torch.save(all_targets, save_prefix + suffix + '.targets.pt')
    torch.save(all_masks, save_prefix + suffix + '.mask.pt')
    print(f'{tag}Saved {data_count} samples → '
          f'{os.path.basename(save_prefix)}{suffix}.*', flush=True)


def _parallel_worker(args: dict):
    """Worker process for parallel data generation.

    Each worker independently generates a chunk of samples
    and saves them as a batch file.
    """
    import os
    import random as _random

    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    # Data generation stays off the Metal offload (bit-identical samples;
    # no N-worker GPU contention). Play-time solving uses it.
    os.environ.setdefault('CFR_GPU', '0')
    torch.set_num_threads(1)

    worker_id = args['worker_id']

    seed = worker_id * 100003 + int(time.time() * 1000) % (2**31)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    _random.seed(seed)

    street = args['street']
    count = args['count']
    save_prefix = args['save_prefix']
    batch_id = args['batch_id']
    nn_street = args['nn_street']
    batch_board_size = args['batch_board_size']
    verbose = args['verbose']
    bucket_count = args.get('bucket_count')
    board_sampling = args.get('board_sampling', 'random')
    shuffle_boards = args.get('shuffle_boards', True)
    force_hand_level = args.get('force_hand_level', False)
    linear_averaging = args.get('linear_averaging', False)
    use_native = args.get('use_native', False)
    save_interval = args.get('save_interval', 0)
    min_pot = args.get('min_pot', 0)
    max_pot = args.get('max_pot', 0)
    fb = args.get('fixed_board')
    fixed_board = torch.tensor(fb, dtype=torch.long) if fb is not None else None
    pot_mode = args.get('pot_mode', 'paper')
    ps = args.get('pot_schedule')
    pot_schedule = torch.tensor(ps, dtype=settings.dtype) if ps is not None else None

    if verbose:
        global _verbose
        _verbose = True

    raw_nn = None
    if nn_street is not None:
        from deepstack.nets.value_nn import ValueNn
        raw_nn = ValueNn(nn_street)

    tag = f'[W{worker_id:02d}]'
    generate_data(street, count, save_prefix, raw_nn=raw_nn,
                  batch_board_size=batch_board_size,
                  batch_id=batch_id, worker_tag=tag,
                  bucket_count=bucket_count,
                  board_sampling=board_sampling,
                  worker_id=worker_id,
                  worker_count=args.get('worker_count', 1),
                  shuffle_boards=shuffle_boards,
                  seed=seed,
                  force_hand_level=force_hand_level,
                  linear_averaging=linear_averaging,
                  use_native=use_native,
                  save_interval=save_interval,
                  min_pot=min_pot,
                  max_pot=max_pot,
                  fixed_board=fixed_board,
                  pot_mode=pot_mode,
                  pot_schedule=pot_schedule)
    return count


def generate_data_parallel(street: int, data_count: int, save_prefix: str,
                           raw_nn=None, batch_board_size: int = 1,
                           num_workers: int = None,
                           bucket_count: int = None,
                           board_sampling: str = 'random',
                           shuffle_boards: bool = True,
                           force_hand_level: bool = False,
                           linear_averaging: bool = False,
                           use_native: bool = False,
                           save_interval: int = 0,
                           min_pot: int = 0,
                           max_pot: int = 0,
                           fixed_board: torch.Tensor | None = None,
                           pot_mode: str = 'paper'):
    """Generate training data using multiple CPU cores.

    Each worker generates an independent chunk and saves its own batch file.

    Args:
        street: which street to generate data for.
        data_count: total samples to generate.
        save_prefix: path prefix for saving files.
        raw_nn: optional ValueNn for the next street (workers reload from disk).
        batch_board_size: samples per board.
        num_workers: number of parallel processes (default: cpu_count - 1).
        bucket_count: override default bucket count (e.g. 169 for auxiliary network).
        force_hand_level: disable bucketed river abstraction (paper: no card abstraction).
    """
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    num_workers = min(num_workers, data_count)

    MIN_SAMPLES_PER_WORKER = 4
    if data_count < num_workers * MIN_SAMPLES_PER_WORKER:
        effective_workers = max(1, data_count // MIN_SAMPLES_PER_WORKER)
        if effective_workers < num_workers:
            print(f'Note: reducing workers {num_workers} → {effective_workers} '
                  f'(need ≥{MIN_SAMPLES_PER_WORKER} samples/worker to offset startup cost)')
            num_workers = effective_workers

    # Build one stratified pot schedule across ALL samples, so the even coverage
    # of the pot range is preserved across workers (each gets a chunk of it).
    full_schedule = None
    if pot_mode == 'stratified':
        lo = min_pot if min_pot > 0 else 1
        hi = max_pot if max_pot > 0 else settings.stack
        full_schedule = stratified_pot_sizes(data_count, lo=lo, hi=hi)

    if num_workers <= 1:
        generate_data(street, data_count, save_prefix, raw_nn=raw_nn,
                      batch_board_size=batch_board_size,
                      bucket_count=bucket_count,
                      board_sampling=board_sampling,
                      worker_id=0,
                      worker_count=1,
                      shuffle_boards=shuffle_boards,
                      force_hand_level=force_hand_level,
                      linear_averaging=linear_averaging,
                      use_native=use_native,
                      save_interval=save_interval,
                      min_pot=min_pot,
                      max_pot=max_pot,
                      fixed_board=fixed_board,
                      pot_mode=pot_mode,
                      pot_schedule=full_schedule)
        return

    nn_street = raw_nn.street if raw_nn is not None else None
    start_id = _next_batch_id(save_prefix, '.raw.pt')

    # With progressive save, each worker may produce multiple batch files.
    # Reserve enough batch IDs per worker.
    batches_per_worker = 1
    if save_interval > 0:
        base_count_est = data_count // max(num_workers, 1)
        batches_per_worker = max(1, (base_count_est + save_interval - 1) // save_interval + 1)

    base_count = data_count // num_workers
    remainder = data_count % num_workers

    worker_args = []
    offset = 0
    for i in range(num_workers):
        count = base_count + (1 if i < remainder else 0)
        if count == 0:
            continue
        chunk = None
        if full_schedule is not None:
            chunk = full_schedule[offset:offset + count].tolist()
        offset += count
        worker_args.append({
            'street': street,
            'count': count,
            'save_prefix': save_prefix,
            'batch_id': start_id + i * batches_per_worker,
            'nn_street': nn_street,
            'batch_board_size': batch_board_size,
            'verbose': _verbose,
            'bucket_count': bucket_count,
            'worker_id': i,
            'worker_count': 1,
            'board_sampling': board_sampling,
            'shuffle_boards': shuffle_boards,
            'force_hand_level': force_hand_level,
            'linear_averaging': linear_averaging,
            'use_native': use_native,
            'save_interval': save_interval,
            'min_pot': min_pot,
            'max_pot': max_pot,
            'fixed_board': fixed_board.tolist() if fixed_board is not None else None,
            'pot_mode': pot_mode,
            'pot_schedule': chunk,
        })

    for wa in worker_args:
        wa['worker_count'] = len(worker_args)

    if str(settings.device) != 'cpu':
        print(f'Note: workers use CPU (parallel CPU cores > shared GPU). '
              f'Use --workers 1 for single-process GPU ({settings.device}) mode.')

    print(f'Launching {len(worker_args)} workers '
          f'({data_count} samples total, ~{base_count}-{base_count+1} each)...',
          flush=True)

    t0 = time.time()
    # Limit each process to 1 thread to avoid contention.
    # IMPORTANT: VECLIB_MAXIMUM_THREADS is for Apple Accelerate (used by the
    # native C solver's cblas_sgemm); without this each worker oversubscribes
    # and 8 workers run slower than 1.  OPENBLAS_NUM_THREADS for OpenBLAS on
    # Linux.  NUMEXPR for NumExpr-using libs.
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'

    # fork is fastest on Linux (inherits single-thread setting); macOS requires spawn
    method = 'fork' if sys.platform == 'linux' else 'spawn'

    # Force workers to CPU: spawned processes inherit env vars, and settings.py
    # reads DEEPSTACK_DEVICE at import time (before _parallel_worker runs).
    # The bucket scheme rides along for the same reason — a spawned worker
    # re-imports settings and would otherwise bucket under the default while
    # the parent used another scheme.
    saved_env = {name: os.environ.get(name)
                 for name in ('DEEPSTACK_DEVICE', 'DEEPSTACK_BUCKET_SCHEME')}
    os.environ['DEEPSTACK_DEVICE'] = 'cpu'
    os.environ['DEEPSTACK_BUCKET_SCHEME'] = settings.bucket_scheme

    ctx = mp.get_context(method)
    with ctx.Pool(len(worker_args)) as pool:
        results = pool.map(_parallel_worker, worker_args)

    for name, value in saved_env.items():
        if value is not None:
            os.environ[name] = value
        else:
            os.environ.pop(name, None)

    torch.set_num_threads(original_threads)

    elapsed = time.time() - t0
    total_generated = sum(results)
    total_accumulated = count_existing_raw_samples(save_prefix)
    print(f'\nAll {len(worker_args)} workers done in {_fmt_time(elapsed)}')
    print(f'Generated this run: {total_generated} samples '
          f'({elapsed/max(total_generated,1):.2f}s per sample effective)')
    print(f'Total accumulated for {os.path.basename(save_prefix)}: '
          f'{total_accumulated} samples')


def generate_train_and_valid(street: int, total_count: int,
                             data_dir: str, raw_nn=None,
                             batch_board_size: int = 1,
                             regenerate_valid: bool = False,
                             num_workers: int = 1,
                             bucket_count: int = None,
                             board_sampling: str = 'random',
                             shuffle_boards: bool = True,
                             force_hand_level: bool = False,
                             linear_averaging: bool = False,
                             use_native: bool = False,
                             save_interval: int = 0,
                             min_pot: int = 0,
                             max_pot: int = 0,
                             fixed_board: torch.Tensor | None = None,
                             pot_mode: str = 'paper'):
    """Generate training data (accumulated) and validation data (once).

    If ``fixed_board`` is given, every sample is generated on that exact board
    and all of them go to the train prefix (no validation split) — used to
    cover specific boards with a fixed number of samples each.

    Train data: each call creates a new numbered batch that adds to existing
    batches. Training script loads and concatenates all batches.

    Valid data: generated once on first run. Subsequent runs skip it
    unless regenerate_valid=True.

    Args:
        street: target street.
        total_count: number of NEW training samples to generate this run.
        data_dir: directory to save data files.
        raw_nn: optional ValueNn for the next street.
        batch_board_size: samples per board.
        regenerate_valid: force re-generation of validation data.
        num_workers: parallel CPU processes (1 = sequential, 0 = auto).
        bucket_count: override default bucket count (e.g. 169 for auxiliary network).
        force_hand_level: disable bucketed river abstraction (paper: no card abstraction).
    """
    if num_workers == 0:
        num_workers = max(1, mp.cpu_count() - 2)
        print(f'Auto-detected {mp.cpu_count()} CPU cores → using {num_workers} workers')

    MAX_VALID_COUNT = 500
    valid_count = max(int(total_count * settings.valid_ratio), 1)
    valid_count = min(valid_count, MAX_VALID_COUNT)
    train_count = total_count - valid_count

    street_names = {
        settings.PREFLOP: 'preflop', settings.FLOP: 'flop',
        settings.TURN: 'turn', settings.RIVER: 'river',
    }
    name = street_names.get(street, f'street_{street}')

    os.makedirs(data_dir, exist_ok=True)

    valid_prefix = os.path.join(data_dir, f'{name}_valid')
    train_prefix = os.path.join(data_dir, f'{name}_train')

    t0 = time.time()

    if fixed_board is not None:
        board = card_tools.canonicalize_board(fixed_board)
        board_str = card_tools.cards_to_string(board)
        print(f'\n--- Fixed-board generation: [{board_str}] '
              f'({total_count} samples → train, no valid split, '
              f'{num_workers} worker(s)) ---')
        if num_workers > 1:
            generate_data_parallel(street, total_count, train_prefix,
                                   raw_nn=raw_nn, batch_board_size=batch_board_size,
                                   num_workers=num_workers, bucket_count=bucket_count,
                                   force_hand_level=force_hand_level,
                                   linear_averaging=linear_averaging,
                                   use_native=use_native, save_interval=save_interval,
                                   min_pot=min_pot, max_pot=max_pot,
                                   fixed_board=board, pot_mode=pot_mode)
        else:
            generate_data(street, total_count, train_prefix,
                          raw_nn=raw_nn, batch_board_size=batch_board_size,
                          bucket_count=bucket_count,
                          force_hand_level=force_hand_level,
                          linear_averaging=linear_averaging,
                          use_native=use_native, save_interval=save_interval,
                          min_pot=min_pot, max_pot=max_pot,
                          fixed_board=board, pot_mode=pot_mode)
        print(f'\nFixed-board generation time: {time.time()-t0:.1f}s')
        return

    valid_exists = len(glob.glob(valid_prefix + '_*.raw.pt')) > 0
    if valid_exists and not regenerate_valid:
        existing = count_existing_raw_samples(valid_prefix)
        print(f'\n--- Validation data already exists ({existing} samples), skipping ---')
        print(f'    (use --regenerate-valid to regenerate)')
    else:
        print(f'\n--- Generating validation data ({valid_count} samples, '
              f'{num_workers} worker(s)) ---')
        if num_workers > 1:
            generate_data_parallel(street, valid_count, valid_prefix,
                                   raw_nn=raw_nn, batch_board_size=batch_board_size,
                                   num_workers=num_workers,
                                   bucket_count=bucket_count,
                                   force_hand_level=force_hand_level,
                                   linear_averaging=linear_averaging,
                                   use_native=use_native,
                                   save_interval=save_interval,
                      min_pot=min_pot, max_pot=max_pot)
        else:
            generate_data(street, valid_count, valid_prefix,
                          raw_nn=raw_nn, batch_board_size=batch_board_size,
                          bucket_count=bucket_count,
                          force_hand_level=force_hand_level,
                          linear_averaging=linear_averaging,
                          use_native=use_native,
                          save_interval=save_interval,
                          min_pot=min_pot, max_pot=max_pot)

    print(f'\n--- Generating training data ({train_count} new samples, '
          f'{num_workers} worker(s)) ---')
    if num_workers > 1:
        generate_data_parallel(street, train_count, train_prefix,
                               raw_nn=raw_nn, batch_board_size=batch_board_size,
                               num_workers=num_workers,
                               bucket_count=bucket_count,
                               force_hand_level=force_hand_level,
                               linear_averaging=linear_averaging,
                               use_native=use_native,
                               save_interval=save_interval,
                               min_pot=min_pot, max_pot=max_pot)
    else:
        generate_data(street, train_count, train_prefix,
                      raw_nn=raw_nn, batch_board_size=batch_board_size,
                      bucket_count=bucket_count,
                      force_hand_level=force_hand_level,
                      linear_averaging=linear_averaging,
                      use_native=use_native,
                      save_interval=save_interval,
                      min_pot=min_pot, max_pot=max_pot)

    elapsed = time.time() - t0
    print(f'\nGeneration time this run: {elapsed:.1f}s '
          f'({elapsed/max(total_count,1):.2f}s per sample)')

