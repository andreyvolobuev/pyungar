"""Bucketize raw samples per mini-batch instead of once onto disk.

Pre-materializing the bucketized tensors costs 46.9 GiB for 2.1M turn samples
at 1000 buckets, 187.8 GiB at 4000 and 375.5 GiB at 8000 — which is the real
reason the bucket count has never been raised. Projecting inside the training
loop is cheap (a few scatter_adds per sample, with the per-board bucket
assignment cached) and makes the bucket count a flag.

Produces output equal to data_generation._bucketize_one_file to within
``allclose(atol=1e-5)`` (the two differ only in float32 summation order:
the reference contracts a (1326, k) 0/1 matrix with a matmul, this module
scatter-adds the same terms). tests/test_raw_dataset.py asserts that equality
at that bar, and it is the load-bearing guarantee for this whole path —
nothing else checks what the network is actually trained on.

Iteration is FILE-MAJOR (``iter_epoch``): the corpus is ~16,432 files of ~128
rows each, so a globally shuffled epoch does roughly one torch.load per sample
touched — measured 35 loads for a 64-sample batch over 40 files, which at real
scale is ~125x read amplification, about 5.5 TB per epoch. ``iter_epoch``
loads each file exactly once per epoch and shuffles rows inside a sliding
window of files, so shuffle quality stays near a global permutation while the
resident set stays bounded. ``batch(indices)`` is kept for random access (the
equality test above uses it) but is NOT how training consumes the dataset.
"""

import glob
import json
import os
from collections import OrderedDict

import numpy as np
import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

# Sidecar row-count cache. Without it, construction torch.loads every file
# just to read payload['pot'].shape[0] — a full 41.6 GiB read before epoch 1.
_MANIFEST_NAME = '.raw_rowcounts.json'

# Shuffle-window budget, in bytes of raw payload held resident. A batch drawn
# from a window of W files sees batch_size / W samples per file; with one file
# per board (scripts/gen_turns_queue.py) that is also samples per board, and
# samples sharing a board share its bucketing, so too few files per window
# biases the gradient. Sizing the window in BYTES rather than files keeps that
# property on both corpus shapes: ~2.6 MiB per turn board file gives ~800
# boards per window, and the older many-boards-per-file chunks give a
# comparable board count for the same bytes.
_DEFAULT_WINDOW_BYTES = 2 << 30

# Cached per board: the bucket index vector and its bincount, ~26 KiB at
# k=1000 — NOT a BucketConversion, whose three dense (1326, k) matrices are
# 17.9 MiB per board (measured) and would need ~244 GiB across 16,432 turn
# boards. Everything training needs is derivable from the index vector.
_INDEX_CACHE_MAX = 4096


def _read_manifest(path: str) -> dict:
    try:
        with open(path) as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_manifest(path: str, manifest: dict) -> None:
    """Best-effort persist. A read-only data dir just means a slower startup."""
    tmp = f'{path}.{os.getpid()}.tmp'
    try:
        with open(tmp, 'w') as handle:
            json.dump(manifest, handle)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class RawBucketDataset:
    """Lazy view over raw sample files that yields trainable batches.

    Files come either from ``files`` (an explicit list — how train.py passes
    the frozen train/valid split, see data_generation.resolve_raw_split) or by
    globbing ``{prefix}_*.raw.pt``.

    ``extra_prefixes`` folds further raw splits in as if they were part of
    ``prefix`` — used by the bootstrap path (``validate=False``) to fold a
    held-out valid split into training instead of holding it out, mirroring
    ``load_data(require_valid=False)``'s behaviour for the non-streaming
    path. A prefix that matches no files contributes nothing (no error),
    same as the non-streaming path treating an absent valid split as "just
    train on what's there".

    ``window_bytes`` bounds the shuffle window (see module docstring);
    ``window_files`` overrides it with an exact file count.
    """

    def __init__(self, prefix: str, bucket_count: int, device: torch.device,
                 extra_prefixes: list[str] | None = None,
                 files: list[str] | None = None,
                 window_files: int | None = None,
                 window_bytes: int = _DEFAULT_WINDOW_BYTES,
                 index_cache_max: int = _INDEX_CACHE_MAX):
        self.bucket_count = int(bucket_count)
        self.device = device
        if files is None:
            prefixes = [prefix] + list(extra_prefixes or [])
            self._files = sorted(
                f for p in prefixes for f in glob.glob(p + '_*.raw.pt'))
            if not self._files:
                patterns = ' or '.join(f'{p}_*.raw.pt' for p in prefixes)
                raise FileNotFoundError(f'No raw samples at {patterns}')
        else:
            self._files = list(files)
            if not self._files:
                raise FileNotFoundError(
                    f'No raw samples in the file list given for {prefix}')

        # Row counts come from the sidecar manifest when it is warm; only
        # new/changed files are opened. Offsets make the global sample index
        # -> (file, row) map a searchsorted instead of a 2.1M-entry list.
        self._counts, self._sizes = self._row_counts(self._files)
        self._offsets = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(self._counts)])
        self._total = int(self._offsets[-1])

        if window_files is not None:
            self.window_files = max(1, int(window_files))
        else:
            mean_bytes = max(1.0, float(np.mean(self._sizes)))
            self.window_files = int(max(1, min(len(self._files),
                                               int(window_bytes / mean_bytes))))

        self._index_cache_max = max(1, int(index_cache_max))
        self._index_cache: OrderedDict = OrderedDict()
        self._cached_file_idx = None
        self._cached_payload = None

    # -- construction helpers -------------------------------------------

    @staticmethod
    def _row_counts(files: list[str]):
        """-> (rows per file, bytes per file), reading only unknown files."""
        counts = np.zeros(len(files), dtype=np.int64)
        sizes = np.zeros(len(files), dtype=np.int64)
        by_dir: dict[str, list[int]] = {}
        for i, path in enumerate(files):
            by_dir.setdefault(os.path.dirname(os.path.abspath(path)),
                              []).append(i)

        for directory, indices in by_dir.items():
            manifest_path = os.path.join(directory, _MANIFEST_NAME)
            manifest = _read_manifest(manifest_path)
            dirty = False
            for i in indices:
                path = files[i]
                stat = os.stat(path)
                sizes[i] = stat.st_size
                key = os.path.basename(path)
                entry = manifest.get(key)
                # Keyed by name AND (mtime, size): a regenerated file with the
                # same name must not silently keep a stale row count.
                if (isinstance(entry, dict)
                        and entry.get('mtime_ns') == stat.st_mtime_ns
                        and entry.get('size') == stat.st_size):
                    counts[i] = int(entry['rows'])
                    continue
                payload = torch.load(path, weights_only=True)
                rows = int(payload['pot'].shape[0])
                del payload
                counts[i] = rows
                manifest[key] = {'rows': rows, 'size': int(stat.st_size),
                                 'mtime_ns': int(stat.st_mtime_ns)}
                dirty = True
            if dirty:
                _write_manifest(manifest_path, manifest)
        return counts, sizes

    # -- basics ----------------------------------------------------------

    def __len__(self) -> int:
        return self._total

    @property
    def files(self) -> list[str]:
        return list(self._files)

    def _locate(self, global_index: int) -> tuple[int, int]:
        """global sample index -> (file index, row within that file)."""
        file_idx = int(np.searchsorted(self._offsets, global_index,
                                       side='right') - 1)
        return file_idx, int(global_index - self._offsets[file_idx])

    def _payload(self, file_idx: int):
        if self._cached_file_idx != file_idx:
            self._cached_payload = torch.load(self._files[file_idx],
                                              weights_only=True)
            self._cached_file_idx = file_idx
        return self._cached_payload

    # -- bucket projection ------------------------------------------------

    def _board_index(self, board: torch.Tensor):
        """-> (valid hand indices, their bucket ids, bucket counts, mask).

        The whole per-board working set: two (n_valid,) int64 vectors and two
        (k,) float vectors. bucketer.compute_buckets has its own cache and a
        persisted table behind it, so a miss here is cheap.
        """
        board = card_tools.canonicalize_board(board)
        key = card_tools.board_to_key(board)
        entry = self._index_cache.get(key)
        if entry is not None:
            self._index_cache.move_to_end(key)
            return entry

        k = self.bucket_count
        buckets = bucketer.compute_buckets(board).to(settings.device)
        valid = torch.nonzero(buckets >= 0).flatten()
        bucket_ids = buckets[valid].to(torch.long)
        counts = torch.bincount(bucket_ids, minlength=k).to(
            settings.dtype)[:k]
        entry = (valid, bucket_ids, counts, counts.clamp(max=1.0))

        self._index_cache[key] = entry
        self._index_cache.move_to_end(key)
        while len(self._index_cache) > self._index_cache_max:
            self._index_cache.popitem(last=False)
        return entry

    def _project(self, entry, card_range: torch.Tensor,
                 card_value: torch.Tensor):
        """-> (bucket range, bucket value) for one player of one sample.

        Mirrors BucketConversion.card_range_to_bucket_range and
        card_value_to_bucket_value exactly, including the empty-mass fallback
        to the UNWEIGHTED bucket mean — the reference contracts with a 0/1
        matrix, this scatter-adds the same terms.
        """
        valid, bucket_ids, counts, _mask = entry
        k = self.bucket_count
        r = card_range[valid]
        v = card_value[valid]

        zeros = torch.zeros(k, dtype=settings.dtype, device=settings.device)
        mass = zeros.clone().index_add_(0, bucket_ids, r)
        weighted = zeros.clone().index_add_(0, bucket_ids, r * v)
        totals = zeros.clone().index_add_(0, bucket_ids, v)
        fallback = totals / counts.clamp(min=1.0)
        value = torch.where(mass > 1e-9, weighted / mass.clamp(min=1e-9),
                            fallback)
        return mass, value

    def _fill_rows(self, rows, payloads, inputs, targets, mask,
                   out_rows=None):
        """Write one batch's worth of (file, row) pairs into the out tensors.

        ``payloads`` maps file index -> loaded payload dict. ``out_rows``
        gives the destination row per entry (default: positional).
        """
        k = self.bucket_count
        if out_rows is None:
            out_rows = range(len(rows))
        for out_row, (file_idx, row) in zip(out_rows, rows):
            payload = payloads[file_idx]
            board = payload['board'][row].to(torch.long)
            entry = self._board_index(board)

            # Matches _bucketize_one_file exactly: the clamp guards only the
            # CFV-normalization divisor (avoids /0 on a degenerate pot); the
            # input pot feature uses the raw, unclamped pot. Real pot samples
            # never go below 100 chips, so this is unreachable through real
            # data, but the two must stay the same quantity as the reference
            # or the equality guarantee would quietly stop being true.
            pot_raw = float(payload['pot'][row])
            pot_clamped = max(pot_raw, 1.0)

            for player, (range_key, cfv_key) in enumerate(
                    (('p1_range', 'p1_cfv'), ('p2_range', 'p2_cfv'))):
                card_range = payload[range_key][row].to(
                    settings.device, settings.dtype)
                card_cfv = payload[cfv_key][row].to(
                    settings.device, settings.dtype)
                lo, hi = player * k, (player + 1) * k
                bucket_range, bucket_value = self._project(
                    entry, card_range, card_cfv / pot_clamped)
                inputs[out_row, lo:hi] = bucket_range.to(self.device)
                targets[out_row, lo:hi] = bucket_value.to(self.device)

            inputs[out_row, -1] = pot_raw / settings.stack
            mask[out_row] = entry[3].repeat(
                settings.player_count).to(self.device)

    def _empty_batch(self, n: int):
        k = self.bucket_count
        return (torch.zeros(n, 2 * k + 1, dtype=settings.dtype,
                            device=self.device),
                torch.zeros(n, 2 * k, dtype=settings.dtype, device=self.device),
                torch.zeros(n, 2 * k, dtype=settings.dtype, device=self.device))

    # -- public access ----------------------------------------------------

    def batch(self, indices: torch.Tensor):
        """-> (inputs, targets, mask) for the given global sample indices.

        Random access, one payload resident at a time. Training uses
        ``iter_epoch`` instead; this stays because the equality test against
        _bucketize_one_file addresses specific rows, and because it is the
        only way to ask for an arbitrary index set.
        """
        n = int(indices.numel())
        inputs, targets, mask = self._empty_batch(n)
        located = [self._locate(int(indices[i])) for i in range(n)]

        # Sorting keeps consecutive samples inside one file, so the single
        # payload slot actually hits instead of thrashing on a shuffled batch.
        for out_row in sorted(range(n), key=lambda i: located[i]):
            file_idx, row = located[out_row]
            self._fill_rows([(file_idx, row)],
                            {file_idx: self._payload(file_idx)},
                            inputs, targets, mask, out_rows=[out_row])
        return inputs, targets, mask

    def iter_epoch(self, batch_size: int, shuffle: bool = True,
                   min_batch: int = 1, generator: torch.Generator = None):
        """Yield (inputs, targets, mask) batches, loading each file ONCE.

        Shuffle order: the file order is permuted, then all rows of a window
        of ``window_files`` files are permuted together and emitted as
        batches. With the default byte budget that is ~800 turn files, so a
        1000-sample batch spans ~800 boards — statistically close to a global
        permutation, at a bounded resident set.

        ``shuffle=False`` walks files and rows in order and carries the
        remainder across window boundaries, so batch composition is EXACTLY
        ``range(0, len(self), batch_size)`` over the global index — that is
        what keeps a streamed validation loss comparable to the
        pre-materialized one. (The carry is only done there: sequential
        leftovers touch a handful of trailing files, whereas a shuffled
        remainder could pin a whole batch's worth of them.)

        ``min_batch`` drops a trailing batch below that many rows (train.py
        passes 2, matching the non-streaming loop; validation passes 1).
        """
        n_files = len(self._files)
        if shuffle:
            order = torch.randperm(n_files, generator=generator).tolist()
        else:
            order = list(range(n_files))

        pending: list[tuple[int, int]] = []
        payloads: dict[int, dict] = {}

        for start in range(0, n_files, self.window_files):
            window = order[start:start + self.window_files]
            rows = []
            for file_idx in window:
                if self._counts[file_idx] == 0:
                    continue
                payloads[file_idx] = torch.load(self._files[file_idx],
                                                weights_only=True)
                rows.extend((file_idx, r)
                            for r in range(int(self._counts[file_idx])))
            if shuffle and rows:
                perm = torch.randperm(len(rows), generator=generator).tolist()
                rows = [rows[i] for i in perm]

            pending.extend(rows)
            while len(pending) >= batch_size:
                chunk, pending = pending[:batch_size], pending[batch_size:]
                yield self._build(chunk, payloads)
            if shuffle:
                # Emit the window remainder rather than carrying it: carrying
                # shuffled rows would pin their files' payloads across the
                # boundary. One short batch per window (~1 % of batches).
                if len(pending) >= min_batch:
                    yield self._build(pending, payloads)
                pending = []
                payloads = {}
            else:
                keep = {file_idx for file_idx, _ in pending}
                payloads = {f: p for f, p in payloads.items() if f in keep}

        if len(pending) >= min_batch:
            yield self._build(pending, payloads)

    def _build(self, rows, payloads):
        inputs, targets, mask = self._empty_batch(len(rows))
        self._fill_rows(rows, payloads, inputs, targets, mask)
        return inputs, targets, mask
