#!/usr/bin/env python3
"""Generated-data comparison: solve the SAME (board, pot, ranges) with the new
sort-showdown path vs the matmul (toggled by DEEPSTACK_NO_FAST_TERMINAL), and
diff the per-hand CFVs that get saved to .raw.pt. Repeated over boards/pots/seeds.
Pass = differences are float-noise (<= a few chips on pot-scale values)."""
import os, sys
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

HC = ct.HAND_COUNT


def solve(board, pot, seed, matmul):
    if matmul:
        os.environ['DEEPSTACK_NO_FAST_TERMINAL'] = '1'
    else:
        os.environ.pop('DEEPSTACK_NO_FAST_TERMINAL', None)
    torch.manual_seed(seed)                      # same seed -> same ranges both ways
    rg = RangeGenerator(); rg.set_board(board)
    rr = torch.zeros(2, 1, HC)
    for p in range(2):
        rg.generate_range(rr[p])
    n = Node(); n.board = ct.canonicalize_board(board); n.street = settings.TURN
    n.current_player = Players.P2; n.bets = [pot, pot]; n.num_actions_this_round = 0
    res = Resolving(force_hand_level=True, use_native=True)
    res.resolve_first_node(n, rr[0, 0].clone(), rr[1, 0].clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players()


boards = ["2s7h9dKc", "AsKdQc8h"]
pots = [8000, 2000, 600]
seeds = [11, 22]
worst = 0.0
print("board        pot   seed   maxCFVdiff   max/pot")
for bs in boards:
    board = ct.string_to_board(bs)
    for pot in pots:
        for seed in seeds:
            a = solve(board, pot, seed, matmul=True)    # matmul reference
            b = solve(board, pot, seed, matmul=False)   # sort + fold
            d = float((a - b).abs().max())
            worst = max(worst, d)
            print(f"{bs:11s} {pot:6d} {seed:5d}   {d:10.4g}   {d/pot:.2e}")
print(f"\nWORST CFV diff (matmul vs sort) over all runs: {worst:.4g}")
print("OK — float-noise only" if worst < 5.0 else "SUSPECT — investigate")
sys.exit(0 if worst < 5.0 else 1)
