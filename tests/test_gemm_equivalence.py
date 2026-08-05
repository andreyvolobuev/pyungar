#!/usr/bin/env python3
"""Sharp detector for terminal-evaluation changes in the C solver
(valid-hand compaction, GPU offload, GEMM merging...).

Full-length runs cannot catch subtle terminal bugs: float32 trajectories
diverge chaotically between backends after hundreds of iterations, hiding
anything smaller than a few percent of the pot. At ONE iteration there is
no chaos: python and native evaluate the same uniform-strategy profile, so
they must agree to GEMM float noise (~1e-3 chips). Any indexing / packing /
scatter bug shows up as chip- to pot-scale error here.

Checks python-vs-native root avg CFVs and per-action children CFVs at
iters=1 and iters=10, on the pot=100 turn tree (largest terminal load,
includes turn all-in + 48 river matrices) and on a river tree.

Usage:
    cd deepstack_nlhe
    python tests/test_gemm_equivalence.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node

RESULTS = []

# (iters, skip, max |python - native| in chips)
STAGES = [(1, 0, 0.05), (10, 5, 1.0)]


def check(name, ok, extra=''):
    RESULTS.append(ok)
    print(('  PASS ' if ok else '  FAIL ') + name + ('  ' + extra if extra else ''))


def solve(street, board_str, pot, iters, skip, use_native):
    settings.cfr_iters[street] = iters
    settings.cfr_skip_iters[street] = skip
    node = Node()
    node.board = card_tools.string_to_board(board_str)
    node.street = street
    node.current_player = Players.P2
    node.bets = [pot, pot]
    node.num_actions_this_round = 0
    p1 = card_tools.get_uniform_range(node.board)
    p2 = card_tools.get_random_range(node.board, torch.Generator().manual_seed(9))
    r = Resolving(force_hand_level=True, use_native=use_native)
    r.resolve_first_node(node, p1, p2, nn_value=None)
    root = r.lookahead.tree
    return (root.avg_cfvs.clone(),
            torch.stack([c.avg_cfvs for c in root.children]))


def run(street, board_str, pot, label):
    for iters, skip, tol in STAGES:
        nat = solve(street, board_str, pot, iters, skip, True)
        py = solve(street, board_str, pot, iters, skip, False)
        d_root = float((nat[0] - py[0]).abs().max())
        d_child = float((nat[1] - py[1]).abs().max())
        worst = max(d_root, d_child)
        check(f'{label} iters={iters}: native == python', worst < tol,
              f'root={d_root:.2e} children={d_child:.2e} chips (tol {tol})')


if __name__ == '__main__':
    run(settings.TURN, 'Ts6d8h2c', 100, 'turn pot=100')
    run(settings.RIVER, 'Ts6d8h2cKd', 100, 'river pot=100')
    n_pass = sum(RESULTS)
    print(f'\n{n_pass}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_pass == len(RESULTS) else 1)
