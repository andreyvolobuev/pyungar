#!/usr/bin/env python3
"""Memory-leak check: call batched_solve repeatedly (as the generation loop does,
one call per pot) and confirm GPU memory returns to baseline each time instead of
growing. Worst-case small pot (biggest tree). Short iters — we test memory, not speed.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve

HC = ct.HAND_COUNT
TURN = settings.TURN
N = int(os.environ.get('BN', '24'))
POT = int(os.environ.get('POT', '150'))
BOARDS = ["2s7h9dKc", "AsKdQc8h", "4d4s9hTc", "Jh8c5s2d",
          "Ts9s8h3c", "6d6h2c2s", "KsQsJd4h", "9c8d7h6s"]


def mksit(bs, seed):
    board = ct.string_to_board(bs)
    torch.manual_seed(seed)
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(rr[p])
    return board, rr[0, 0].clone(), rr[1, 0].clone()


print(f"device={settings.device} N={N} pot={POT}  (5 calls; allocated must NOT grow)")
for it in range(5):
    sits = [mksit(BOARDS[i % len(BOARDS)], it * 100 + i) for i in range(N)]
    bs = [s[0] for s in sits]
    p1 = [s[1] for s in sits]
    p2 = [s[2] for s in sits]
    batched_solve(bs, p1, p2, POT, TURN, iters=60, skip=20)
    if settings.device.type == 'cuda':
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"  call {it}: allocated_after={alloc:.2f}GB  peak={peak:.2f}GB", flush=True)
        torch.cuda.reset_peak_memory_stats()
