#!/usr/bin/env python3
"""Precompute per-board bucket assignments for every canonical board of a
street and persist them as a lookup table.

Why: assigning buckets on a board requires equity-CDF features (48 river
rollouts per turn board; 1176 two-card completions per flop board). Computing
that lazily at play time costs ~0.3-0.6s per TURN board — and NextRoundValue
needs all 49 turn boards of the current flop (~20-30s on the first flop
decision of every hand), or all 22,100 flops at the pre-flop root (days).

Bucket assignments are suit-covariant: relabeling suits jointly on the board
and the hand leaves equity features (and therefore the nearest centroid)
unchanged. So it suffices to store one row per canonical (suit-isomorphism
class) board — 16,432 turns / 1,755 flops — and answer queries for any raw
board through the hand permutation that maps it onto its canonical
representative (see bucketer._table_lookup).

Output: data/buckets/{street}_bucket_table.pt
    {'street': int, 'keys': (M, C) int64, 'buckets': (M, 1326) int16}

Usage (from deepstack_nlhe/, venv active; centroids must be fitted first):
    python scripts/build_bucket_tables.py --street turn --workers 6
    python scripts/build_bucket_tables.py --street flop --workers 6
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# CPU only; each worker is single-threaded (parallelism is across boards).
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import torch  # noqa: E402

from deepstack import settings  # noqa: E402
from deepstack.buckets import bucketer  # noqa: E402

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}


def _worker(args):
    idx, key, scheme = args
    import torch as _t
    board = _t.tensor(key, dtype=_t.long)
    street = bucketer.card_tools.board_to_street(board)
    # Compute through the DIRECT path for the scheme, never compute_buckets:
    # a table for this scheme may already exist (rebuild) and must not be
    # consulted while producing its own replacement.
    if scheme == 'global':
        buckets = _t.full((1326,), -1, dtype=_t.long)
        buckets = bucketer._compute_buckets_global_direct(board, buckets, street)
    else:
        from deepstack.buckets import coverage_modes
        if scheme == 'perboard':
            from deepstack.buckets import perboard as _pb
            buckets = _pb.perboard_kmeans_buckets(board, bucketer.BUCKET_COUNT)
        elif scheme == 'rank':
            buckets = coverage_modes.rank_buckets(board, bucketer.BUCKET_COUNT)
        else:
            buckets = coverage_modes.balanced_buckets(
                board, bucketer.BUCKET_COUNT, bucketer.load_centroids(street))
        buckets = buckets.to(_t.long).cpu()
    return idx, buckets.to(_t.int16)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--workers', type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    p.add_argument('--force', action='store_true')
    p.add_argument('--scheme', default='global', choices=('global', 'rank', 'balanced', 'perboard'),
                   help='Assignment scheme the table encodes. Tables are '
                        'per-scheme: rows built under one scheme are '
                        'meaningless under another.')
    args = p.parse_args()

    street = _STREETS[args.street]
    out_path = bucketer.bucket_table_path(street, args.scheme)
    if os.path.exists(out_path) and not args.force:
        print(f'{out_path} already exists. Use --force to rebuild.')
        return

    if args.scheme in ('global', 'balanced'):
        bucketer.load_centroids(street)  # fail fast if centroids missing
    boards = bucketer.enumerate_canonical_boards(street)
    keys = [tuple(int(c) for c in b.tolist()) for b in boards]
    print(f'{args.street} [{args.scheme}]: {len(keys)} canonical boards, '
          f'{args.workers} workers', flush=True)

    buckets = torch.full((len(keys), 1326), -1, dtype=torch.int16)
    t0 = time.time()
    tasks = [(i, k, args.scheme) for i, k in enumerate(keys)]
    method = 'fork' if sys.platform == 'linux' else 'spawn'
    ctx = mp.get_context(method)
    done = 0
    # Progress ~40 lines per run regardless of street (flop boards are ~50x
    # more expensive than turn boards — a fixed 500-board period was silent
    # for hours on the 1755-board flop build).
    period = max(1, len(keys) // 40)
    with ctx.Pool(args.workers) as pool:
        for idx, row in pool.imap_unordered(_worker, tasks, chunksize=4):
            buckets[idx] = row
            done += 1
            if done % period == 0 or done == len(keys):
                el = time.time() - t0
                print(f'  {done}/{len(keys)}  ({el:.0f}s, '
                      f'ETA {el / done * (len(keys) - done):.0f}s)', flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + f'.tmp.{os.getpid()}'
    torch.save({'street': street,
                'scheme': args.scheme,
                'keys': torch.tensor(keys, dtype=torch.long),
                'buckets': buckets}, tmp)
    os.replace(tmp, out_path)
    print(f'saved {tuple(buckets.shape)} -> {out_path} '
          f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
