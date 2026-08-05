#!/usr/bin/env python3
"""Fold-only baseline (run with the fold-only dylib): time the fast path
(fold-reduction + MATMUL showdown). Combine with the sort run's numbers to
isolate the sort-showdown's incremental gain over the already-deployed fold."""
import os, sys, time
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

board = ct.string_to_board("2s7h9dKc"); HC = ct.HAND_COUNT


def solve(pot):
    os.environ.pop('DEEPSTACK_NO_FAST_TERMINAL', None)  # fast path = fold + matmul showdown
    torch.manual_seed(99)
    rg = RangeGenerator(); rg.set_board(board)
    rr = torch.zeros(2, 1, HC)
    for p in range(2):
        rg.generate_range(rr[p])
    n = Node(); n.board = ct.canonicalize_board(board); n.street = settings.TURN
    n.current_player = Players.P2; n.bets = [pot, pot]; n.num_actions_this_round = 0
    t = time.time()
    res = Resolving(force_hand_level=True, use_native=True)
    res.resolve_first_node(n, rr[0, 0].clone(), rr[1, 0].clone(), bet_sizing=BetSizing([1.0]))
    return time.time() - t


print("pot       fold-only (fold + matmul-showdown)")
for pot in [10000, 3000, 800]:
    tf = solve(pot)
    print(f"{pot:6d}   {tf:7.2f}s", flush=True)
