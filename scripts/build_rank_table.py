#!/usr/bin/env python3
"""Precompute treys showdown ranks for every canonical 5-card board.

evaluator.batch_eval (1326 pure-Python treys evaluations per board) is the
single hot primitive behind terminal-equity construction and bucket features:
a cold flop all-in matrix triggers ~2,350 of these calls (~35-40s at play
time). Ranks are suit-covariant — rank(h | B) == rank(sigma h | sigma B) for
any suit relabeling sigma — so one row per canonical river class (134,459 of
C(52,5) = 2,598,960 boards) answers every 5-card board through a hand
permutation, in ~1ms instead of ~15ms of treys calls.

Output: data/buckets/river_rank_table.pt
    {'keys': (M, 5) int8, 'ranks': (M, 1326) int16}   (~360 MB)
Rank semantics match treys: lower = stronger, 0 = hand blocked by the board.

Usage (from deepstack_nlhe/, venv active):
    python scripts/build_rank_table.py --workers 6
"""

import argparse
import itertools
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import torch  # noqa: E402

from deepstack import settings  # noqa: E402
from deepstack.cards import card_tools  # noqa: E402
from deepstack.cards import evaluator  # noqa: E402


def canonical_river_keys() -> list[tuple[int, ...]]:
    seen = set()
    for combo in itertools.combinations(range(settings.card_count), 5):
        key = card_tools.suit_canonical_key(
            torch.tensor(combo, dtype=torch.long))
        seen.add(key)
    return sorted(seen)


def _worker(args):
    idx, key = args
    board = torch.tensor(key, dtype=torch.long)
    ranks = evaluator._batch_eval_treys(board)
    return idx, ranks.to(torch.int16).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int,
                   default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    out_path = evaluator.rank_table_path()
    if os.path.exists(out_path) and not args.force:
        print(f'{out_path} already exists. Use --force to rebuild.')
        return

    t0 = time.time()
    print('enumerating canonical 5-card boards...', flush=True)
    keys = canonical_river_keys()
    print(f'  {len(keys)} canonical rivers ({time.time() - t0:.0f}s)', flush=True)

    ranks = torch.zeros(len(keys), card_tools.HAND_COUNT, dtype=torch.int16)
    tasks = list(enumerate(keys))
    method = 'fork' if sys.platform == 'linux' else 'spawn'
    ctx = mp.get_context(method)
    done = 0
    t0 = time.time()
    with ctx.Pool(args.workers) as pool:
        for idx, row in pool.imap_unordered(_worker, tasks, chunksize=64):
            ranks[idx] = row
            done += 1
            if done % 5000 == 0 or done == len(keys):
                el = time.time() - t0
                print(f'  {done}/{len(keys)}  ({el:.0f}s, '
                      f'ETA {el / done * (len(keys) - done):.0f}s)', flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + f'.tmp.{os.getpid()}'
    torch.save({'keys': torch.tensor(keys, dtype=torch.int8),
                'ranks': ranks}, tmp)
    os.replace(tmp, out_path)
    print(f'saved {tuple(ranks.shape)} -> {out_path} '
          f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
