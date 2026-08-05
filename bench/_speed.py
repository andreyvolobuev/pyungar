#!/usr/bin/env python3
"""Measure native solve time: pure matmul vs sort+fold (same board/pot/ranges)."""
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


def solve(pot, matmul):
    if matmul:
        os.environ['DEEPSTACK_NO_FAST_TERMINAL'] = '1'
    else:
        os.environ.pop('DEEPSTACK_NO_FAST_TERMINAL', None)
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


print("pot       matmul   sort+fold   speedup")
for pot in [10000, 3000, 800]:
    tm = solve(pot, True)
    ts = solve(pot, False)
    print(f"{pot:6d}   {tm:7.2f}s   {ts:7.2f}s   {tm/ts:.2f}x", flush=True)
