#!/usr/bin/env python3
"""Confirm whether per-board equity is already reused across pots (item 2).
Solve N boards COLD (empty cache), then the SAME boards at a DIFFERENT pot
(warm cache). If warm is much faster, the TerminalEquity cache already does
what 'item 2' proposed -> no refactor needed."""
import time
import itertools

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve
from deepstack.solver import terminal_equity as te

TURN = settings.TURN
HC = ct.HAND_COUNT
N = 6
combos = list(itertools.combinations(range(52), 4))
cards = [ct.canonicalize_board(torch.tensor(combos[i * 4000], dtype=torch.long))
         for i in range(N)]


def mkr(b):
    rg = RangeGenerator()
    rg.set_board(b)
    r = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(r[p])
    return r[0, 0].clone(), r[1, 0].clone()


p1, p2 = [], []
for c in cards:
    a, b = mkr(c)
    p1.append(a)
    p2.append(b)

ITERS = 30
te._TERMINAL_EQUITY_CACHE.clear()

t = time.perf_counter()
batched_solve(cards, p1, p2, 500, TURN, iters=ITERS, skip=15)   # COLD
t_cold = time.perf_counter() - t
cache_after = len(te._TERMINAL_EQUITY_CACHE)

t = time.perf_counter()
batched_solve(cards, p1, p2, 800, TURN, iters=ITERS, skip=15)   # SAME boards, diff pot -> WARM
t_warm = time.perf_counter() - t

print(f"N={N} boards, {ITERS} iters")
print(f"  cold solve (empty cache): {t_cold:5.1f}s")
print(f"  cache entries after cold: {cache_after}  (== N means all boards cached)")
print(f"  warm solve (same boards, pot 800): {t_warm:5.1f}s")
print(f"  cache already saves: {t_cold - t_warm:5.1f}s  ({(1 - t_warm / t_cold) * 100:.0f}% faster)")
print("  => item 2 ALREADY done by TE cache" if cache_after == N and t_warm < 0.9 * t_cold
      else "  => cache NOT fully reusing -> item 2 worth implementing")
