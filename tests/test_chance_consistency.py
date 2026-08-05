#!/usr/bin/env python3
"""Chance-node probability must be conditional on BOTH players' hole cards.

P(next board | h1, h2) = 1 / C(unseen - 4, draw). The all-in terminal equity
matrices already use this convention (turn all-in averages 48 rivers / 44),
so the chance-node denominator must match — otherwise the identical showdown
reached via "see the river" vs. "all-in call on the turn" differs by a
constant factor (46/44 ≈ 1.045) and every river-continuation line is
systematically undervalued in solves and training targets.

Usage:
    cd deepstack_nlhe
    python tests/test_chance_consistency.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.settings import Players
from deepstack.solver.terminal_equity import TerminalEquity
from deepstack.solver.tree_builder import PokerTreeBuilder, Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.solver.lookahead import Lookahead


def build_turn_lookahead(board_str: str) -> tuple:
    board = ct.canonicalize_board(ct.string_to_board(board_str))
    root = Node()
    root.board = board
    root.street = settings.TURN
    root.current_player = Players.P2
    root.bets = [1000, 1000]
    root.num_actions_this_round = 0
    tree = PokerTreeBuilder().build_tree(root, limit_to_street=False,
                                         bet_sizing=BetSizing([1.0]))
    la = Lookahead(force_hand_level=True)
    la.build_lookahead(tree)
    return board, tree, la


def find_chance(node: Node):
    if (not node.terminal and node.current_player == Players.chance
            and node.children):
        return node
    for child in node.children:
        found = find_chance(child)
        if found is not None:
            return found
    return None


def make_synthetic_chance(board_cards: list[int], child_boards: torch.Tensor) -> Node:
    """Minimal chance node as _compute_chance_denominator sees it."""
    node = Node()
    node.board = torch.tensor(board_cards, dtype=torch.long)
    node.current_player = Players.chance
    node._dim = ct.HAND_COUNT
    node._bucketed = False
    for i in range(child_boards.shape[0]):
        child = Node()
        child.board = child_boards[i]
        node.children.append(child)
    return node


def test_turn_denominator_is_44():
    _, tree, _ = build_turn_lookahead('AsKh7d2c')
    ch = find_chance(tree)
    assert ch is not None, 'no chance node found in turn tree'
    valid = ct.get_possible_hand_indexes(tree.board) > 0
    vals = torch.unique(ch._chance_denom[valid])
    assert vals.numel() == 1 and float(vals[0]) == 44.0, (
        f'turn->river chance denominator must be 44 (boards compatible with '
        f'both hands), got {vals.tolist()}')
    print('PASS turn->river chance denominator == 44')


def test_flop_denominator_is_45():
    flop = ct.canonicalize_board(ct.string_to_board('AsKh7d'))
    turns = ct.get_next_round_boards(flop)
    node = make_synthetic_chance(flop.tolist(), turns)
    la = Lookahead(force_hand_level=True)
    denom = la._compute_chance_denominator(node)
    valid = ct.get_possible_hand_indexes(flop) > 0
    vals = torch.unique(denom[valid])
    assert vals.numel() == 1 and float(vals[0]) == 45.0, (
        f'flop->turn chance denominator must be 45, got {vals.tolist()}')
    print('PASS flop->turn chance denominator == 45')


def test_preflop_denominator_is_17296():
    flops = ct.get_next_round_boards(torch.tensor([], dtype=torch.long))
    node = make_synthetic_chance([], flops[:3])
    la = Lookahead(force_hand_level=True)
    denom = la._compute_chance_denominator(node)
    vals = torch.unique(denom)
    assert vals.numel() == 1 and float(vals[0]) == 17296.0, (
        f'preflop->flop chance denominator must be C(48,3)=17296, '
        f'got {vals.tolist()}')
    print('PASS preflop->flop chance denominator == 17296')


def test_chance_path_matches_allin_path():
    """The same showdown valued through the chance node (as the CFR backward
    pass computes it: sum masked-range river values, divide by denominator)
    must equal the turn all-in terminal equity value."""
    board, tree, _ = build_turn_lookahead('AsKh7d2c')
    ch = find_chance(tree)

    te_turn = TerminalEquity()
    te_turn.set_board(board)
    valid = ct.get_possible_hand_indexes(board)
    r = valid / valid.sum()
    v_allin = torch.mv(te_turn.equity_matrix.t(), r)

    acc = torch.zeros(ct.HAND_COUNT, dtype=settings.dtype)
    for child in ch.children:
        te_r = TerminalEquity()
        te_r.set_board(child.board)
        acc += torch.mv(te_r.equity_matrix.t(), r * child._hand_mask)
    v_chance = acc / ch._chance_denom

    # Absolute tolerance in equity units (values span ~[-1, 1]): fp32
    # summation noise is ~1e-5; the 46/44 bias produces diffs ~0.04.
    diff = (v_chance - v_allin).abs().max()
    assert float(diff) < 1e-4, (
        f'chance-path and all-in-path showdown values diverge: max abs '
        f'difference {float(diff):.6f} (expected ~0; 46/44 bias gives ~0.04)')
    print('PASS chance path == all-in path (max abs diff %.2e)' % float(diff))


def main():
    test_turn_denominator_is_44()
    test_flop_denominator_is_45()
    test_preflop_denominator_is_17296()
    test_chance_path_matches_allin_path()
    print('ALL PASS')


if __name__ == '__main__':
    main()
