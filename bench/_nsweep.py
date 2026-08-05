#!/usr/bin/env python3
"""Minimal batched-solver throughput probe (NO single comparison).
Times batched_solve at two iter counts, extrapolates to 1000 iters,
reports samples/h. POT and BN (batch size) via env.
  POT=300 BN=16 python _nsweep.py
"""
import os
import time
import itertools

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve

TURN = settings.TURN
HC = ct.HAND_COUNT
POT = int(os.environ.get('POT', '4000'))
N = int(os.environ.get('BN', '16'))
LO, HI = 15, 45

# N spread-out distinct valid 4-card boards
_combos = list(itertools.combinations(range(52), 4))
_step = len(_combos) // N
cards = [ct.canonicalize_board(torch.tensor(_combos[i * _step], dtype=torch.long))
         for i in range(N)]


def mkrange(board):
    rg = RangeGenerator()
    rg.set_board(board)
    r = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(r[p])
    return r[0, 0].clone(), r[1, 0].clone()


p1, p2 = [], []
for c in cards:
    a, b = mkrange(c)
    p1.append(a)
    p2.append(b)


def t(iters):
    if settings.device.type == 'cuda':
        torch.cuda.synchronize()
    s = time.perf_counter()
    batched_solve(cards, p1, p2, POT, TURN, iters=iters, skip=10)
    if settings.device.type == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter() - s


lo = t(LO)
hi = t(HI)
per = (hi - lo) / (HI - LO)
setup = lo - LO * per
t1000 = setup + 1000 * per
print(f"pot={POT} N={N}: setup={setup:5.1f}s  per_iter={per*1000:6.1f}ms  "
      f"1000it={t1000:6.1f}s  ->  {N/t1000*3600:5.0f} samp/h  "
      f"(per-board {t1000/N:.2f}s)")
