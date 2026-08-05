#!/usr/bin/env python3
"""Preflop all-in equity must average over boards compatible with both hands.

The number of 3-card flops compatible with two known 2-card hands is
C(48,3) = 17296, not 22100 - 4 = 22096 (the "-4" shortcut is only valid for
1-card draws). Dividing by 22096 understates every preflop all-in showdown
value by a factor 17296/22096 = 0.783.

The full preflop matrix is too expensive to build in a test (22,100 flops,
each recursing through 49 turns x 48 rivers), so the child level of the
recursion is stubbed with a constant-1 payoff carrying the real blocking
masks: averaging a constant 1 over all flops compatible with both hands must
give exactly 1.0 for every valid hand pair. The stub replaces only the
expensive exact sub-values; the preflop-level aggregation and divisor under
test run unmodified.

Usage:
    cd deepstack_nlhe
    python tests/test_preflop_allin_equity.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.solver import terminal_equity as te_mod
from deepstack.solver.terminal_equity import TerminalEquity, HAND_NON_COLLISION_MATRIX


N_FAKE_FLOPS = 5  # enough to exercise aggregation; divisor must not depend on it


def masked_ones(board: torch.Tensor) -> torch.Tensor:
    """Constant-1 payoff with the real per-board blocking structure."""
    m = HAND_NON_COLLISION_MATRIX.clone().to(settings.device)
    mask = ct.get_possible_hand_indexes(board)
    m.mul_(mask.unsqueeze(0))
    m.mul_(mask.unsqueeze(1))
    return m


def test_preflop_divisor_is_pair_conditional():
    all_flops = ct.get_next_round_boards(torch.tensor([], dtype=torch.long))
    fake_flops = all_flops[:N_FAKE_FLOPS]

    real_next = ct.get_next_round_boards
    real_msm = TerminalEquity._set_call_matrix_multi_street

    def fake_next(board):
        if board is None or board.numel() == 0:
            return fake_flops
        return real_next(board)

    def fake_msm(self, board):
        if board is None or board.numel() == 0:
            return real_msm(self, board)
        self.equity_matrix.copy_(masked_ones(board))

    ct.get_next_round_boards = fake_next
    te_mod.card_tools.get_next_round_boards = fake_next
    TerminalEquity._set_call_matrix_multi_street = fake_msm
    try:
        te = TerminalEquity()
        te.equity_matrix = torch.zeros(
            ct.HAND_COUNT, ct.HAND_COUNT,
            dtype=settings.dtype, device=settings.device)
        real_msm(te, torch.tensor([], dtype=torch.long))
        result = te.equity_matrix

        flop_mask_sum = torch.zeros_like(result)
        for i in range(fake_flops.shape[0]):
            flop_mask_sum.add_(masked_ones(fake_flops[i]))
        expected = flop_mask_sum / 17296.0

        diff = (result - expected).abs().max()
        assert float(diff) < 1e-6, (
            f'preflop all-in aggregation must divide by C(48,3)=17296 '
            f'(boards compatible with both hands); max abs deviation from '
            f'expected: {float(diff):.6f} — dividing by 22100-4=22096 (or by '
            f'a child-count-dependent value) produces this mismatch')
        print('PASS preflop all-in divisor == C(48,3) = 17296')
    finally:
        ct.get_next_round_boards = real_next
        te_mod.card_tools.get_next_round_boards = real_next
        TerminalEquity._set_call_matrix_multi_street = real_msm
        te_mod._TERMINAL_EQUITY_CACHE.clear()


def main():
    test_preflop_divisor_is_pair_conditional()
    print('ALL PASS')


if __name__ == '__main__':
    main()
