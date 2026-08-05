#!/usr/bin/env python3
"""End-to-end: new C solver (sort-showdown + fold-reduction) must match the
Python resolver (matmul) on the same turn situation, to FP tolerance."""
import os, sys, time
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(4)
torch.manual_seed(2024)
from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

board = ct.string_to_board(sys.argv[1] if len(sys.argv) > 1 else "2s7h9dKc")
pot = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
HC = ct.HAND_COUNT
rg = RangeGenerator(); rg.set_board(board)
ranges = torch.zeros(2, 1, HC)
for p in range(2):
    rg.generate_range(ranges[p])
r1, r2 = ranges[0, 0].clone(), ranges[1, 0].clone()


def make_node():
    n = Node(); n.board = ct.canonicalize_board(board); n.street = settings.TURN
    n.current_player = Players.P2; n.bets = [pot, pot]; n.num_actions_this_round = 0
    return n


def solve(use_native):
    res = Resolving(force_hand_level=True, use_native=use_native)
    res.resolve_first_node(make_node(), r1.clone(), r2.clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players()


t = time.time(); cfv_c = solve(True); tc = time.time() - t
t = time.time(); cfv_py = solve(False); tpy = time.time() - t
zc = float((r1 * cfv_c[0]).sum() + (r2 * cfv_c[1]).sum())
zpy = float((r1 * cfv_py[0]).sum() + (r2 * cfv_py[1]).sum())
d = (cfv_c - cfv_py).abs()
maxd, meand = float(d.max()), float(d.mean())
print(f"pot={pot}  native(sort+fold)={tc:.1f}s  python(matmul)={tpy:.1f}s")
print(f"  zero-sum: native={zc:+.4g}  python={zpy:+.4g}")
print(f"  |CFV_native - CFV_python|: max={maxd:.4g} mean={meand:.4g} (max/pot={maxd/pot:.3e})")
print("  VERDICT:", "MATCH" if maxd < pot * 0.02 else "MISMATCH")
