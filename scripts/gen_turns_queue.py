#!/usr/bin/env python3
"""Per-board work queue for canonical (suit-isomorphic) turn boards.

There are 16,432 canonical turn boards (see README). This driver processes them
one board at a time, in parallel across `--workers` boards:

  worker takes 1 board  ->  solves N samples (default 12 per paper pot interval
  = 60)  ->  atomically saves ONE file per board:
      data/train_samples/turn_train_<board>.raw.pt

"Done" is marked by the existence of that file. The file is written atomically
(temp + rename) and ONLY after a successful solve, so an interrupted run can
never leave a board half-done or lose it — at worst a board is re-solved and the
file is overwritten ("better to save twice than to lose one"). The master list
data/turn_work/canonical_turns.txt is never mutated, so it can't get corrupted;
already-done boards (file exists) are simply skipped.

Pots: the paper's 5 intervals {[100,200),[200,400),[400,2000),[2000,6000),
[6000,19950]}, with --samples-per-interval (default 12) uniform integer pots
drawn per interval, so every board covers all five intervals equally.

Usage (from deepstack_nlhe/, venv active):
  python scripts/gen_turns_queue.py --workers 6 --max-boards 200
  python scripts/gen_turns_queue.py --status
  # independent machines without shared storage: give each a disjoint slice
  python scripts/gen_turns_queue.py --workers 6 --shard 0/4

When all boards are done you will have 16,432 files; then:
  python scripts/bucketize_samples.py --street turn
"""

import argparse
import glob
import itertools
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings  # noqa: E402
from deepstack.cards import card_tools  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get('TURN_WORK_DIR', os.path.join(REPO, 'data', 'turn_work'))
MASTER = os.path.join(WORK, 'canonical_turns.txt')
OUT_DIR = os.environ.get('TURN_OUT_DIR', os.path.join(REPO, 'data', 'train_samples'))
PREFIX = 'turn_train'


def board_file(board_str):
    """Path for the first-pass file (no suffix). Backward compatible."""
    return os.path.join(OUT_DIR, f'{PREFIX}_{board_str}.raw.pt')


def board_pass_files(board_str):
    """All existing pass files for a board (turn_train_<b>.raw.pt and _<n>.raw.pt)."""
    return sorted(glob.glob(os.path.join(OUT_DIR, f'{PREFIX}_{board_str}*.raw.pt')))


def next_pass_path(board_str):
    """Path for the next not-yet-used pass file for this board.

    Pass 0 (no suffix) is the first-run file; passes 1,2,... are appends.
    """
    base = os.path.join(OUT_DIR, f'{PREFIX}_{board_str}')
    if not os.path.exists(base + '.raw.pt'):
        return base + '.raw.pt'
    n = 1
    while os.path.exists(f'{base}_{n}.raw.pt'):
        n += 1
    return f'{base}_{n}.raw.pt'


def _canonical_board_string(cards):
    """Suit-relabeled canonical board (min over the 24 suit permutations)."""
    rs = [(c // 4, c % 4) for c in cards]
    best = None
    for perm in itertools.permutations(range(4)):
        mapped = tuple(sorted((r, perm[s]) for (r, s) in rs))
        if best is None or mapped < best:
            best = mapped
    cards = sorted(r * 4 + s for (r, s) in best)
    return ''.join(card_tools.card_to_string(c) for c in cards)


def build_master():
    os.makedirs(WORK, exist_ok=True)
    print('Building canonical turn board list (a few seconds)...', flush=True)
    reps = sorted({_canonical_board_string(c)
                   for c in itertools.combinations(range(settings.card_count), 4)})
    with open(MASTER, 'w') as f:
        f.write('\n'.join(reps) + '\n')
    print(f'  wrote {len(reps)} boards -> {MASTER}', flush=True)


def read_master():
    if not os.path.exists(MASTER):
        build_master()
    with open(MASTER) as f:
        return [ln.strip() for ln in f if ln.strip()]


def is_done(board_str):
    """Considered done (skippable) if ANY pass file exists for this board."""
    return len(board_pass_files(board_str)) > 0


# ---- worker (runs in a separate process; one board per call) ----------------

def _init_worker():
    import os
    import torch
    torch.set_num_threads(1)
    # Forked workers inherit the parent's RNG state; without re-seeding, every
    # worker draws IDENTICAL pots and ranges (only the board differs), which
    # collapses range diversity by ~num_workers (observed: all workers drew the
    # same sample-1 pot). Seed each worker uniquely from OS entropy so pots and
    # ranges are independent across workers and across runs.
    torch.manual_seed(int.from_bytes(os.urandom(8), 'little'))


def _solve_and_save(args):
    board_str, samples_per_interval, use_native, append = args
    import torch
    from deepstack.cards import card_tools as ct
    from deepstack.datagen import data_generation as dg

    # In default mode, the first existing pass file is a "done" mark; skip.
    # In append mode, never skip — always write the next-pass file.
    if not append and os.path.exists(board_file(board_str)):
        return (board_str, -2)            # -2 = skipped (already done)
    out_path = next_pass_path(board_str) if append else board_file(board_str)
    pass_suffix = os.path.basename(out_path)[len(f'{PREFIX}_{board_str}'):-len('.raw.pt')]
    pass_tag = f'pass{pass_suffix or "0"}'

    print(f'[start] {board_str} {pass_tag} ({os.getpid()})', flush=True)
    board = ct.string_to_board(board_str)
    raw = dg.generate_board_raw(board, samples_per_interval=samples_per_interval,
                                force_hand_level=True, use_native=use_native,
                                tag=f'{board_str} {pass_tag}', progress=True)
    n = int(raw['pot'].shape[0])
    if n == 0:
        return (board_str, -1)            # -1 = failed (nothing solved)
    tmp = f'{out_path}.tmp.{os.getpid()}'
    torch.save(raw, tmp)
    os.replace(tmp, out_path)             # atomic publish == done mark
    return (board_str, n)


# ---- driver -----------------------------------------------------------------

def status():
    master = read_master()
    per_board_counts = [len(board_pass_files(b)) for b in master]
    covered = sum(1 for n in per_board_counts if n > 0)
    files = sum(per_board_counts)
    multi = sum(1 for n in per_board_counts if n > 1)
    print(f'master         : {len(master)}')
    print(f'boards covered : {covered}  (≥1 pass file)')
    print(f'boards remaining: {len(master) - covered}')
    print(f'total raw files: {files}  (across all passes)')
    print(f'boards w/ 2+ passes: {multi}')
    print(f'progress       : {covered}/{len(master)} '
          f'({100.0 * covered / max(len(master), 1):.1f}%)')


def _parse_shard(s):
    i, n = s.split('/')
    i, n = int(i), int(n)
    if not (0 <= i < n and n > 0):
        raise argparse.ArgumentTypeError('shard must be I/N with 0 <= I < N')
    return (i, n)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=6,
                   help='Number of boards solved in parallel.')
    p.add_argument('--max-boards', type=int, default=0,
                   help='Max boards to process THIS run (0 = until none left).')
    p.add_argument('--samples-per-interval', type=int, default=12,
                   help='Samples per paper pot interval (x5 intervals = per-board total).')
    p.add_argument('--shard', type=_parse_shard, default=None,
                   help='I/N — only consider boards with index %% N == I (for '
                        'independent machines).')
    p.add_argument('--no-native', action='store_true',
                   help='Disable the C solver (pure-Python CFR).')
    p.add_argument('--status', action='store_true', help='Print progress and exit.')
    p.add_argument('--append', action='store_true',
                   help='Do NOT skip boards that already have a file; for each '
                        'board, write the next-pass file '
                        '(turn_train_<board>_1.raw.pt, _2.raw.pt, ...). Use to '
                        'add more samples to boards already generated, without '
                        'losing existing data.')
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    if args.status:
        status()
        return

    master = read_master()
    if args.shard is not None:
        i, n = args.shard
        master = [b for idx, b in enumerate(master) if idx % n == i]
        print(f'shard {i}/{n}: {len(master)} boards in scope')

    # In append mode, every master board is "to do" (we add the next-pass file).
    todo = master[:] if args.append else [b for b in master if not is_done(b)]
    if args.max_boards > 0:
        todo = todo[:args.max_boards]

    use_native = not args.no_native
    spi = args.samples_per_interval
    per_board = spi * len(__import__('data_generation')._POT_INTERVALS)
    mode = 'APPEND (next-pass)' if args.append else 'default (skip if done)'
    print(f'Boards to do this run: {len(todo)} | {per_board} samples/board '
          f'({spi}/interval x5) | {args.workers} workers | native={use_native} '
          f'| mode={mode}')
    if not todo:
        status()
        return

    # Workers use CPU; pin BLAS threads so N processes don't oversubscribe.
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    os.environ['DEEPSTACK_DEVICE'] = 'cpu'
    # Data generation stays off the Metal offload: keeps samples bit-identical
    # across runs/machines and leaves the GPU out of N-worker contention.
    os.environ.setdefault('CFR_GPU', '0')

    tasks = [(b, spi, use_native, args.append) for b in todo]
    method = 'fork' if sys.platform == 'linux' else 'spawn'
    ctx = mp.get_context(method)

    t0 = time.time()
    done = failed = 0
    failed_boards = []
    with ctx.Pool(max(1, args.workers), initializer=_init_worker) as pool:
        for k, (board_str, n) in enumerate(
                pool.imap_unordered(_solve_and_save, tasks), 1):
            if n == -1:
                failed += 1
                failed_boards.append(board_str)
                tag = 'FAILED'
            elif n == -2:
                tag = 'skip (exists)'
            else:
                done += 1
                tag = f'{n} samples'
            elapsed = time.time() - t0
            print(f'[{k}/{len(tasks)}] {board_str}: {tag} '
                  f'| {_eta(elapsed, k, len(tasks))}', flush=True)

    print(f'\nThis run: {done} boards saved, {failed} failed, '
          f'{time.time()-t0:.0f}s total.')
    if failed_boards:
        print('failed boards:', ' '.join(failed_boards[:20]),
              '...' if len(failed_boards) > 20 else '')
    status()
    print('\nWhen all boards are done: python scripts/bucketize_samples.py --street turn')


def _eta(elapsed, done, total):
    if done == 0:
        return 'ETA ?'
    per = elapsed / done
    rem = per * (total - done)
    return f'{per:.0f}s/board, ETA {rem/60:.1f}m'


if __name__ == '__main__':
    main()
