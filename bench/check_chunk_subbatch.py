#!/usr/bin/env python3
"""TDD: solve_chunk_at_pot sub-batches a chunk's boards by pot (smaller batch
for big pots) and MUST yield the same per-board CFVs as one big batched_solve.
This guards the slicing/concat wiring (grouping invariance of the solver)."""
import itertools

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve
from deepstack.datagen.batched_gen import solve_chunk_at_pot, batch_n_for_pot

TURN = settings.TURN
HC = ct.HAND_COUNT

combos = list(itertools.combinations(range(52), 4))
cards = [ct.canonicalize_board(torch.tensor(combos[i * 5000], dtype=torch.long))
         for i in range(4)]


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

POT = 18000   # big -> batch_n_for_pot(POT, 4) == 2 -> two sub-batches of 2
assert batch_n_for_pot(POT, 4) == 2, "test setup: big pot should halve the batch"
ITERS, SKIP = 30, 15

ref = batched_solve(cards, p1, p2, POT, TURN, iters=ITERS, skip=SKIP)         # one N=4
got = solve_chunk_at_pot(cards, p1, p2, POT, 4, iters=ITERS, skip=SKIP)       # two N=2
assert got.shape == ref.shape, (got.shape, ref.shape)
d = (got - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)
print(f"reldiff sub-batched vs single: {d:.2e}")
assert d < 1e-3, f"sub-batching changed CFVs: reldiff={d}"
print("PASS: sub-batched == single (per-board CFVs match)")
