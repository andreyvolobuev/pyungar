#!/usr/bin/env python3
"""Is the batched turn solver actually FASTER (and where does time go)?

Measures setup (build N trees + 48 river equity matrices each) vs per-iteration
solve cost, for batched vs N single solves, then extrapolates to production
1000 iters. Reveals the real bottleneck (matmul -> GPU helps; setup/Python-loop
-> GPU won't help without deeper work).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players
from deepstack.datagen.batched_solver import batched_solve

HC = ct.HAND_COUNT
TURN = settings.TURN
POT = int(os.environ.get("POT","4000"))
BOARDS = ["2s7h9dKc", "AsKdQc8h", "4d4s9hTc", "Jh8c5s2d",
          "Ts9s8h3c", "6d6h2c2s", "KsQsJd4h", "9c8d7h6s"]


def sync():
    if settings.device.type == 'mps':
        torch.mps.synchronize()
    elif settings.device.type == 'cuda':
        torch.cuda.synchronize()


def mksit(bs, seed):
    board = ct.string_to_board(bs)
    torch.manual_seed(seed)
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(rr[p])
    return board, rr[0, 0].clone(), rr[1, 0].clone()


def single(board, p1, p2, iters, skip):
    settings.cfr_iters[TURN] = iters
    settings.cfr_skip_iters[TURN] = skip
    n = Node()
    n.board = ct.canonicalize_board(board)
    n.street = TURN
    n.current_player = Players.P2
    n.bets = [POT, POT]
    n.num_actions_this_round = 0
    res = Resolving(force_hand_level=True, use_native=False)
    res.resolve_first_node(n, p1.clone(), p2.clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players()


N = int(os.environ.get('BN', '8'))
LO, HI = 30, 90
sits = [mksit(BOARDS[i % len(BOARDS)], i + 1) for i in range(N)]
bs = [s[0] for s in sits]
p1 = [s[1] for s in sits]
p2 = [s[2] for s in sits]
print(f"device={settings.device}  N={N}  pot={POT}")


def t_batch(iters, skip):
    t = time.perf_counter()
    batched_solve(bs, p1, p2, POT, TURN, iters=iters, skip=skip)
    sync()
    return time.perf_counter() - t


def t_single(iters, skip):
    t = time.perf_counter()
    for i in range(N):
        single(*sits[i], iters, skip)
    sync()
    return time.perf_counter() - t


def model(fn, label):
    lo = fn(LO, 10)
    hi = fn(HI, 10)
    per = (hi - lo) / (HI - LO)
    setup = lo - LO * per
    t1000 = setup + 1000 * per
    print(f"  {label:14s} setup={setup:6.1f}s  per_iter={per * 1000:6.1f}ms  "
          f"=> 1000it={t1000:7.1f}s")
    return setup, per, t1000


print("== timing model (extrapolated to 1000 iters) ==")
s_set, s_per, s_1000 = model(t_single, f"single x{N}")
b_set, b_per, b_1000 = model(t_batch, "batched")

print(f"\n  speedup (1000it, batched vs {N}x single): {s_1000 / b_1000:.2f}x")
print(f"  batched throughput: {N / b_1000 * 3600:6.0f} samples/h (1 process, 1 device)")
print(f"  single  throughput: {N / s_1000 * 3600:6.0f} samples/h (1 core, serial)")
print(f"  setup share of batched 1000it: {b_set / b_1000 * 100:.0f}%  "
      f"(setup = build {N}x48 river matrices; CPU/treys-bound, GPU can't help)")
