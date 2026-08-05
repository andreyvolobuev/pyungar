#!/usr/bin/env python3
"""Quick smoke test: run C extension on a small solve and compare with Python.

Unlike test_cfr_native.py which needs pre-generated fixtures,
this test generates and compares in the same process.

Usage:
    cd deepstack_nlhe
    python tests/test_cfr_quick.py
"""

import sys
import os
import time

os.environ['DEEPSTACK_DEVICE'] = 'cpu'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.tree_builder import Node, PokerTreeBuilder
from deepstack.solver.lookahead import Lookahead

HC = card_tools.HAND_COUNT


def make_test_case(pot=500):
    """Create a turn test case with known inputs."""
    torch.manual_seed(42)

    board = torch.tensor([0, 4, 8, 12], dtype=torch.long)  # Ac, 2c, 3c, 4c
    board = card_tools.canonicalize_board(board)

    rg = RangeGenerator()
    rg.set_board(board)
    ranges = torch.zeros(2, HC, dtype=settings.dtype, device=settings.device)
    rg.generate_range(ranges[:1])
    rg.generate_range(ranges[1:])

    node = Node()
    node.board = board.clone()
    node.street = settings.TURN
    node.current_player = Players.P2
    node.bets = [pot, pot]
    node.num_actions_this_round = 0

    return node, ranges[0], ranges[1]


def solve_python(node, p1_range, p2_range):
    """Solve using Python CFR."""
    builder = PokerTreeBuilder()
    tree = builder.build_tree(node, limit_to_street=False)

    la = Lookahead(force_hand_level=True, linear_averaging=False, use_native=False)
    la.build_lookahead(tree)
    la.resolve_first_node(p1_range, p2_range)

    return {
        'avg_cfvs': tree.avg_cfvs.clone(),
        'avg_strategy': tree.avg_strategy.clone() if tree.avg_strategy is not None else None,
        'num_nodes': len(la._forward_order),
    }


def solve_native(node, p1_range, p2_range):
    """Solve using C CFR extension."""
    builder = PokerTreeBuilder()
    tree = builder.build_tree(node, limit_to_street=False)

    la = Lookahead(force_hand_level=True, linear_averaging=False, use_native=True)
    la.build_lookahead(tree)
    la.resolve_first_node(p1_range, p2_range)

    return {
        'avg_cfvs': tree.avg_cfvs.clone(),
        'avg_strategy': tree.avg_strategy.clone() if tree.avg_strategy is not None else None,
        'num_nodes': len(la._forward_order),
    }


def main():
    node, p1, p2 = make_test_case(pot=500)

    print(f'Test case: board={node.board.tolist()}, pot={node.bets[0]}')

    # Python solve
    print('Running Python CFR...', end=' ', flush=True)
    t0 = time.time()
    py_result = solve_python(node, p1.clone(), p2.clone())
    py_time = time.time() - t0
    print(f'{py_time:.1f}s ({py_result["num_nodes"]} nodes)')

    # Native solve
    try:
        from deepstack.native.cfr_bridge import solve_native as _check
    except ImportError as e:
        print(f'\nC extension not available: {e}')
        print('Build it: cd cfr_native && gcc -O2 -shared -fPIC '
              '-DACCELERATE_NEW_LAPACK -framework Accelerate -o libcfr.dylib cfr_solver.c')
        return

    print('Running Native CFR...', end=' ', flush=True)
    t0 = time.time()
    nat_result = solve_native(node, p1.clone(), p2.clone())
    nat_time = time.time() - t0
    print(f'{nat_time:.1f}s')

    # Compare
    cfv_diff = (py_result['avg_cfvs'] - nat_result['avg_cfvs']).abs()
    max_cfv = cfv_diff.max().item()
    mean_cfv = cfv_diff.mean().item()

    print(f'\nResults:')
    print(f'  Python time:  {py_time:.1f}s')
    print(f'  Native time:  {nat_time:.1f}s')
    print(f'  Speedup:      {py_time/nat_time:.1f}x')
    print(f'  Max CFV diff:  {max_cfv:.6e}')
    print(f'  Mean CFV diff: {mean_cfv:.6e}')

    if py_result['avg_strategy'] is not None and nat_result['avg_strategy'] is not None:
        strat_diff = (py_result['avg_strategy'] - nat_result['avg_strategy']).abs()
        print(f'  Max strat diff: {strat_diff.max().item():.6e}')

    if max_cfv < 1e-3:
        print('\n  PASS — results match within tolerance')
    elif max_cfv < 1e-1:
        print('\n  WARN — small differences (may be float32 accumulation order)')
    else:
        print('\n  FAIL — significant differences')


if __name__ == '__main__':
    main()
