#!/usr/bin/env python3
"""Vectorized all-in equity rollup vs the per-river reference recursion.

The fast path (rank-table gathers + chunked sign sums with the blocked-hand
sentinel) must reproduce the legacy per-river construction exactly (integer
comparison sums divided by the same compatible-completion count).

Skips (with a notice) when data/buckets/river_rank_table.pt is absent.

Usage:
    cd deepstack_nlhe
    python tests/test_fast_terminal_equity.py [--flops 1] [--turns 2]
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator
from deepstack.solver.terminal_equity import TerminalEquity


def _random_board(street: int) -> torch.Tensor:
    n = settings.board_cards_cumulative[street]
    cards = random.sample(range(settings.card_count), n)
    return card_tools.canonicalize_board(torch.tensor(cards, dtype=torch.long))


def _reference_matrix(board: torch.Tensor) -> torch.Tensor:
    """Legacy construction, bypassing the fast path and the TE cache."""
    HC = card_tools.HAND_COUNT
    te = TerminalEquity()
    street = card_tools.board_to_street(board)
    te.equity_matrix = torch.zeros(HC, HC, dtype=settings.dtype,
                                   device=settings.device)
    if street == settings.TURN:
        next_boards = card_tools.get_next_round_boards(board)
        tmp = torch.zeros(HC, HC, dtype=settings.dtype, device=settings.device)
        for i in range(next_boards.shape[0]):
            tmp.zero_()
            te._get_last_round_call_matrix(next_boards[i], tmp)
            te.equity_matrix.add_(tmp)
        te.equity_matrix.div_(card_tools.compatible_board_count(board.numel()))
    else:
        te._set_call_matrix_multi_street(board)
    return te.equity_matrix


def check(board: torch.Tensor) -> float:
    te = TerminalEquity()
    fast = te._fast_rollup_matrix(board)
    assert fast is not None, 'rank table row missing'
    ref = _reference_matrix(board)
    return float((fast - ref).abs().max())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--turns', type=int, default=2)
    p.add_argument('--flops', type=int, default=1)
    p.add_argument('--seed', type=int, default=3)
    args = p.parse_args()
    random.seed(args.seed)

    if not os.path.exists(evaluator.rank_table_path()):
        print(f'SKIP: no rank table at {evaluator.rank_table_path()} — '
              f'build with scripts/build_rank_table.py')
        sys.exit(0)

    worst = 0.0
    for _ in range(args.turns):
        b = _random_board(settings.TURN)
        d = check(b)
        worst = max(worst, d)
        print(f'PASS turn all-in {card_tools.cards_to_string(b)}: '
              f'max|fast-ref|={d:.2e}')
    for _ in range(args.flops):
        b = _random_board(settings.FLOP)
        d = check(b)
        worst = max(worst, d)
        print(f'PASS flop all-in {card_tools.cards_to_string(b)}: '
              f'max|fast-ref|={d:.2e}')
    assert worst < 1e-5, f'fast rollup diverges: {worst}'
    print('ALL PASS')
