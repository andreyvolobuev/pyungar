#!/usr/bin/env python3
"""Deterministic benchmark using fixed fixtures.

Solves 5 pre-selected fixtures of varying tree sizes and reports
per-case and total timing. Uses the same inputs every run, so results
are directly comparable across machines and code changes.

Usage:
    cd deepstack_nlhe
    source venv/bin/activate

    # Benchmark Python CFR:
    python scripts/benchmark_fixed.py

    # Benchmark native C CFR:
    python scripts/benchmark_fixed.py --native

    # Skip the largest case (faster):
    python scripts/benchmark_fixed.py --native --skip-xl
"""

import sys
import os
import time
import argparse

os.environ['DEEPSTACK_DEVICE'] = 'cpu'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.solver.tree_builder import Node, PokerTreeBuilder
from deepstack.solver.lookahead import Lookahead

# 5 fixture cases covering the full range of tree sizes.
# Data is embedded directly so no fixture files are needed on the machine.
BENCHMARK_CASES = [
    {'id': 'XS',  'fixture': 'case_0016.pt', 'label': 'XS  (pot=19058, ~441 nodes)'},
    {'id': 'S',   'fixture': 'case_0007.pt', 'label': 'S   (pot=5976,  ~2907 nodes)'},
    {'id': 'M',   'fixture': 'case_0009.pt', 'label': 'M   (pot=1359,  ~13725 nodes)'},
    {'id': 'L',   'fixture': 'case_0003.pt', 'label': 'L   (pot=806,   ~22227 nodes)'},
    {'id': 'XL',  'fixture': 'case_0018.pt', 'label': 'XL  (pot=293,   ~46005 nodes)'},
]


def solve_case(inputs: dict, use_native: bool) -> dict:
    """Solve one fixture and return timing info."""
    board = inputs['board'].to(settings.device)
    pot = inputs['pot']
    p1_range = inputs['p1_range'].to(settings.device)
    p2_range = inputs['p2_range'].to(settings.device)

    node = Node()
    node.board = board.clone()
    node.street = inputs['street']
    node.current_player = inputs['current_player']
    node.bets = [pot, pot]
    node.num_actions_this_round = 0

    builder = PokerTreeBuilder()

    t0 = time.time()
    tree = builder.build_tree(node, limit_to_street=False)

    la = Lookahead(force_hand_level=True, linear_averaging=False,
                   use_native=use_native)
    la.build_lookahead(tree)
    t_setup = time.time() - t0

    t1 = time.time()
    la.resolve_first_node(p1_range, p2_range)
    t_solve = time.time() - t1

    t_total = time.time() - t0
    num_nodes = len(la._forward_order)

    return {
        'setup_s': t_setup,
        'solve_s': t_solve,
        'total_s': t_total,
        'num_nodes': num_nodes,
    }


def main():
    parser = argparse.ArgumentParser(description='Deterministic CFR benchmark')
    parser.add_argument('--native', action='store_true',
                        help='Use native C extension')
    parser.add_argument('--skip-xl', action='store_true',
                        help='Skip XL case (saves ~5-10 min)')
    parser.add_argument('--fixtures-dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                             'tests', 'fixtures'),
                        help='Directory with fixture files')
    args = parser.parse_args()

    backend = 'native' if args.native else 'python'

    if args.native:
        try:
            from deepstack.native.cfr_bridge import solve_native  # noqa: F401
            print('Backend: native C extension')
        except ImportError as e:
            print(f'Error: C extension not available: {e}')
            sys.exit(1)
    else:
        print('Backend: Python')

    print(f'Device: {settings.device}')
    print(f'CFR iterations: {settings.cfr_iters[settings.TURN]}')
    print()

    cases = BENCHMARK_CASES
    if args.skip_xl:
        cases = [c for c in cases if c['id'] != 'XL']

    # Load fixtures
    loaded = []
    for case in cases:
        path = os.path.join(args.fixtures_dir, case['fixture'])
        if not os.path.exists(path):
            print(f"  SKIP {case['label']} — fixture not found: {path}")
            continue
        fixture = torch.load(path, weights_only=False)
        loaded.append((case, fixture['inputs']))

    if not loaded:
        print('\nNo fixtures found. Generate them first:')
        print('  python tests/generate_cfr_fixtures.py --count 50')
        sys.exit(1)

    # Run benchmark
    print(f'{"Case":<35} {"Nodes":>7} {"Setup":>7} {"Solve":>8} {"Total":>8}')
    print('-' * 70)

    total_time = 0.0
    results = []

    for case, inputs in loaded:
        print(f'  {case["label"]:<33}', end='', flush=True)
        result = solve_case(inputs, use_native=args.native)
        total_time += result['total_s']
        results.append((case, result))

        print(f' {result["num_nodes"]:>7} '
              f'{result["setup_s"]:>6.1f}s '
              f'{result["solve_s"]:>7.1f}s '
              f'{result["total_s"]:>7.1f}s')

    print('-' * 70)
    print(f'  {"TOTAL":<33} {"":>7} {"":>7} {"":>8} {total_time:>7.1f}s')

    # Weighted estimate for 100K samples
    # Weight by pot distribution: XS/S/M/L/XL roughly correspond to
    # the 5 pot intervals from the paper
    if len(results) == 5:
        weighted = sum(r['total_s'] for _, r in results) / 5.0
        est_100k = weighted * 100_000
        print(f'\n  Weighted avg per sample: {weighted:.1f}s')
        print(f'  Estimate for 100K samples (1 worker): {est_100k/86400:.1f} days')
        print(f'  Estimate for 100K samples (8 workers): {est_100k/8/86400:.1f} days')


if __name__ == '__main__':
    main()
