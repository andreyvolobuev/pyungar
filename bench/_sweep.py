#!/usr/bin/env python3
"""Sweep batch size N: batched turn-solve throughput (extrapolated to 1000 iters)
+ peak GPU memory, to pick the optimal batch that fits 24GB. Stops at OOM.

  POT=4000 BN_LIST=8,16,24,32,48 DEEPSTACK_DEVICE=cuda venv/bin/python _sweep.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve

HC = ct.HAND_COUNT
TURN = settings.TURN
POT = int(os.environ.get('POT', '4000'))
N_LIST = [int(x) for x in os.environ.get('BN_LIST', '8,16,24,32,48').split(',')]
BOARDS = ["2s7h9dKc", "AsKdQc8h", "4d4s9hTc", "Jh8c5s2d",
          "Ts9s8h3c", "6d6h2c2s", "KsQsJd4h", "9c8d7h6s"]
LO, HI = 30, 90


def sync():
    if settings.device.type == 'cuda':
        torch.cuda.synchronize()
    elif settings.device.type == 'mps':
        torch.mps.synchronize()


def mksit(bs, seed):
    board = ct.string_to_board(bs)
    torch.manual_seed(seed)
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(rr[p])
    return board, rr[0, 0].clone(), rr[1, 0].clone()


print(f"device={settings.device}  pot={POT}")
print(f"{'N':>4} {'setup':>7} {'per_it':>8} {'1000it':>8} {'samp/h':>8} {'peakGB':>7}")
for N in N_LIST:
    try:
        sits = [mksit(BOARDS[i % len(BOARDS)], i + 1) for i in range(N)]
        bs = [s[0] for s in sits]
        p1 = [s[1] for s in sits]
        p2 = [s[2] for s in sits]
        if settings.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        def tb(it, sk):
            t = time.perf_counter()
            batched_solve(bs, p1, p2, POT, TURN, iters=it, skip=sk)
            sync()
            return time.perf_counter() - t

        lo = tb(LO, 10)
        hi = tb(HI, 10)
        per = (hi - lo) / (HI - LO)
        setup = lo - LO * per
        t1000 = setup + 1000 * per
        peak = (torch.cuda.max_memory_allocated() / 1e9
                if settings.device.type == 'cuda' else 0.0)
        print(f"{N:>4} {setup:>6.1f}s {per * 1000:>7.0f}ms {t1000:>7.0f}s "
              f"{N / t1000 * 3600:>8.0f} {peak:>6.1f}", flush=True)
    except RuntimeError as e:
        print(f"{N:>4} OOM/ERROR: {str(e)[:70]}", flush=True)
        break
