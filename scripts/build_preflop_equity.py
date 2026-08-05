#!/usr/bin/env python3
"""Precompute the pre-flop all-in showdown equity matrix.

A pre-flop lookahead contains a shove-call terminal whose equity matrix
averages the river showdown over all C(52,5) = 2,598,960 rollouts. The
legacy recursion needs days of pure-Python treys calls for that single
matrix, which made the very first pre-flop re-solve infeasible at play
time. This script builds it once from the precomputed river rank table
(scripts/build_rank_table.py must run first) and persists the exact int32
comparison sums; terminal_equity divides by C(48,5) on load.

Output: data/buckets/preflop_equity.pt  (~7 MB)

Usage (from deepstack_nlhe/, venv active):
    python scripts/build_preflop_equity.py --workers 6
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

import math  # noqa: E402
import torch  # noqa: E402

from deepstack import settings  # noqa: E402
from deepstack.cards import card_tools  # noqa: E402
from deepstack.cards import evaluator  # noqa: E402
from deepstack.solver.terminal_equity import _BLOCKED_RANK, preflop_equity_path  # noqa: E402

HC = card_tools.HAND_COUNT


def _worker(shard):
    """Accumulate comparison sums over one shard of the C(52,5) boards."""
    shard_idx, shard_count, chunk = shard
    acc = torch.zeros(HC, HC, dtype=torch.int32)
    rows = []

    def _flush():
        nonlocal rows
        if not rows:
            return
        rc = torch.stack(rows)
        rc = torch.where(rc == 0,
                         torch.tensor(_BLOCKED_RANK, dtype=rc.dtype), rc)
        a = rc.unsqueeze(2)
        b = rc.unsqueeze(1)
        acc.add_((a > b).sum(dim=0).to(torch.int32))
        acc.sub_((a < b).sum(dim=0).to(torch.int32))
        rows = []

    n_done = 0
    for i, combo in enumerate(
            itertools.combinations(range(settings.card_count), 5)):
        if i % shard_count != shard_idx:
            continue
        board = torch.tensor(combo, dtype=torch.long)
        row = evaluator.batch_eval_int16(board)
        if row is None:
            raise RuntimeError('river rank table required — run '
                               'scripts/build_rank_table.py first')
        rows.append(row)
        n_done += 1
        if len(rows) >= chunk:
            _flush()
    _flush()
    return shard_idx, n_done, acc


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int,
                   default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    p.add_argument('--chunk', type=int, default=16)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    out_path = preflop_equity_path()
    if os.path.exists(out_path) and not args.force:
        print(f'{out_path} already exists. Use --force to rebuild.')
        return
    if not os.path.exists(evaluator.rank_table_path()):
        print(f'ERROR: no rank table at {evaluator.rank_table_path()} — '
              f'run scripts/build_rank_table.py first')
        sys.exit(1)

    total_boards = math.comb(settings.card_count, 5)
    print(f'{total_boards} five-card boards, {args.workers} workers', flush=True)

    t0 = time.time()
    acc = torch.zeros(HC, HC, dtype=torch.int32)
    tasks = [(i, args.workers, args.chunk) for i in range(args.workers)]
    method = 'fork' if sys.platform == 'linux' else 'spawn'
    ctx = mp.get_context(method)
    boards_done = 0
    with ctx.Pool(args.workers) as pool:
        for shard_idx, n_done, part in pool.imap_unordered(_worker, tasks):
            acc.add_(part)
            boards_done += n_done
            print(f'  shard {shard_idx}: +{n_done} boards '
                  f'({boards_done}/{total_boards}, {time.time()-t0:.0f}s)',
                  flush=True)

    divisor = math.comb(settings.card_count
                        - settings.player_count * settings.hand_card_count, 5)
    tmp = out_path + f'.tmp.{os.getpid()}'
    torch.save({'sums': acc, 'divisor': divisor,
                'total_boards': total_boards}, tmp)
    os.replace(tmp, out_path)
    print(f'saved sums {tuple(acc.shape)} divisor={divisor} -> {out_path} '
          f'({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
