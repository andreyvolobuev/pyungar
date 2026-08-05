#!/usr/bin/env python3
"""Bug vs trajectory: compare sort vs matmul at increasing CFR iteration counts
(skip=0 so all iters average). If they match at 1 iter and diverge over many,
the per-call showdown is correct and it's a float-trajectory effect. If they
differ at 1 iter, the C showdown itself is wrong on this case."""
import os, sys
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

board = ct.string_to_board("AsKdQc8h"); pot = 600; seed = 22
HC = ct.HAND_COUNT


def solve(matmul, iters):
    settings.cfr_iters[settings.TURN] = iters
    settings.cfr_skip_iters[settings.TURN] = 0
    if matmul:
        os.environ['DEEPSTACK_NO_FAST_TERMINAL'] = '1'
    else:
        os.environ.pop('DEEPSTACK_NO_FAST_TERMINAL', None)
    torch.manual_seed(seed)
    rg = RangeGenerator(); rg.set_board(board)
    rr = torch.zeros(2, 1, HC)
    for p in range(2):
        rg.generate_range(rr[p])
    n = Node(); n.board = ct.canonicalize_board(board); n.street = settings.TURN
    n.current_player = Players.P2; n.bets = [pot, pot]; n.num_actions_this_round = 0
    res = Resolving(force_hand_level=True, use_native=True)
    res.resolve_first_node(n, rr[0, 0].clone(), rr[1, 0].clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players()


for it in [1, 10, 100]:
    a = solve(True, it); b = solve(False, it)
    print(f"iters={it:4d}: sort-vs-matmul maxdiff = {float((a - b).abs().max()):.4g}")
