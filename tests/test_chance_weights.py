#!/usr/bin/env python3
"""NN-boundary chance weights must condition on BOTH players' hole cards.

NextRoundValue averages per-next-board NN values into the current street's
CFVs. The weight per board must be P(board | h1, h2) = 1 / C(unseen - 4, draw):
- flop -> turn boundary: 1 / (52 - 3 - 4) = 1/45            (not 1/47)
- preflop -> flop boundary: 1 / C(52 - 4, 3) = 1/17296      (not 1/19600)
A too-small weight uniformly shrinks every boundary value relative to the
exactly-computed fold/all-in values inside the same solve (flop solves), and
uniformly shrinks all aux targets (preflop enumeration) by 17296/19600.

Usage:
    cd deepstack_nlhe
    python tests/test_chance_weights.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack.cards import card_tools as ct


def test_compatible_board_count_formula():
    from deepstack.nets.next_round_value import compatible_board_count
    assert compatible_board_count(3) == 45, (
        f'flop->turn: expected 45 boards compatible with both hands, '
        f'got {compatible_board_count(3)}')
    assert compatible_board_count(4) == 44, (
        f'turn->river: expected 44, got {compatible_board_count(4)}')
    assert compatible_board_count(0) == 17296, (
        f'preflop->flop: expected C(48,3)=17296, got {compatible_board_count(0)}')
    print('PASS compatible_board_count: 3->45, 4->44, 0->17296')


def test_next_round_value_flop_weight():
    from deepstack.nets.next_round_value import NextRoundValue
    nrv = NextRoundValue(None, ct.string_to_board('AsKh7d'))
    got = 1.0 / nrv._weight
    assert abs(got - 45.0) < 1e-9, (
        f'NextRoundValue weight for a flop board must be 1/45, got 1/{got:g}')
    print('PASS NextRoundValue flop->turn weight == 1/45')


def main():
    test_compatible_board_count_formula()
    test_next_round_value_flop_weight()
    print('ALL PASS')


if __name__ == '__main__':
    main()
