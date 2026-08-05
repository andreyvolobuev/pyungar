#!/usr/bin/env python3
"""Bucketed river terminal equity must be a pair-mean, not a row-mean.

In the bucketed river abstraction, the CFR loop computes
value[b2] = sum_b1 bucket_range[b1] * M[b1, b2] and broadcasts value[b2] to
every member hand of b2. That decoding is only consistent with
M[b1, b2] = mean over (h1 in b1, h2 in b2) of card_eq[h1, h2]. Dividing by
|b1| only (row-mean) makes value[b2] a SUM over b2's member hands — inflating
every bucketed river value by the bucket size (hundreds of hands collapse
into one bucket on boards with many tied equities).

Usage:
    cd deepstack_nlhe
    python tests/test_bucket_te_normalization.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.buckets import bucketer
from deepstack.solver.lookahead import Lookahead
from deepstack.solver.terminal_equity import TerminalEquity

BOARD = 'AsKsQs7d2c'  # river board


def test_bucket_te_is_pair_mean():
    board = ct.canonicalize_board(ct.string_to_board(BOARD))
    buckets = bucketer.compute_buckets(board)
    bucket_idx = buckets.clamp(min=0).to(torch.long)
    valid_mask = (buckets >= 0).to(settings.dtype)

    la = Lookahead(force_hand_level=False)
    bucket_te = la._build_bucket_te(board, bucket_idx, valid_mask)

    card_te = TerminalEquity()
    card_te.set_board(board)
    eq = card_te.equity_matrix

    counts = torch.zeros(settings.bucket_count, dtype=settings.dtype)
    counts.scatter_add_(0, bucket_idx, valid_mask)

    # Pick the largest buckets (where row-mean vs pair-mean differ the most)
    # plus a singleton, and compare against the brute-force pair mean.
    order = counts.argsort(descending=True)
    test_b2 = [int(order[0]), int(order[1])]
    singles = (counts == 1).nonzero().squeeze(1)
    if singles.numel() > 0:
        test_b2.append(int(singles[0]))
    b1 = int(order[0])
    members_b1 = ((bucket_idx == b1) & (valid_mask > 0)).nonzero().squeeze(1)

    for b2 in test_b2:
        members_b2 = ((bucket_idx == b2) & (valid_mask > 0)).nonzero().squeeze(1)
        expected = eq[members_b1][:, members_b2].mean()
        got = bucket_te.equity_matrix[b1, b2]
        assert abs(float(got - expected)) < 1e-5, (
            f'bucket_te[{b1},{b2}] must be the pair mean of card equities '
            f'({float(expected):.6f}), got {float(got):.6f} '
            f'(|b1|={int(counts[b1])}, |b2|={int(counts[b2])}; a row-mean '
            f'inflates the value by |b2|)')
    print(f'PASS bucket TE is pair-mean (checked b2 sizes: '
          f'{[int(counts[b]) for b in test_b2]})')


def main():
    test_bucket_te_is_pair_mean()
    print('ALL PASS')


if __name__ == '__main__':
    main()
