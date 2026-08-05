#!/usr/bin/env python3
"""Is the pot=600 outlier a sort bug or inherent CFR float-trajectory divergence?
Solve the same case 3 ways and compare. If native-matmul ALSO diverges from
python-matmul by ~the same amount, the case is just CFR-FP-sensitive (sort OK)."""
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

board = ct.string_to_board("AsKdQc8h"); pot = 600; seed = 22
HC = ct.HAND_COUNT


def solve(mode):
    if mode == 'matmul':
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
    res = Resolving(force_hand_level=True, use_native=(mode != 'python'))
    res.resolve_first_node(n, rr[0, 0].clone(), rr[1, 0].clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players()


A1 = solve('matmul'); A2 = solve('matmul'); B = solve('sort'); P = solve('python')
md = lambda x, y: float((x - y).abs().max())
print(f"native-matmul determinism (A1 vs A2): {md(A1, A2):.4g}  (should be 0)")
print(f"native-matmul vs python-matmul:       {md(A1, P):8.4g}  ({md(A1, P)/pot:.2e} of pot)")
print(f"native-sort   vs python-matmul:       {md(B, P):8.4g}  ({md(B, P)/pot:.2e} of pot)")
print(f"native-sort   vs native-matmul:       {md(B, A1):8.4g}  ({md(B, A1)/pot:.2e} of pot)")
print("\nIf matmul-vs-python ~ sort-vs-matmul -> inherent CFR FP-sensitivity (sort OK).")
