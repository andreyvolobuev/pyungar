#!/usr/bin/env python3
"""Sort-based river hand strength must equal the matrix reference EXACTLY.

The reference builds three 1326x1326 boolean matrices per river (~15-25ms);
the fast path counts wins/ties by sorting ranks and correcting for the ~91
colliding opponents per hand (~1ms). Both produce integer win/tie/opponent
counts below 2^11, so the float32 (wins + 0.5*ties) / total is bit-identical
when the counts match — this test requires torch.equal, zero tolerance.

Usage:
    cd deepstack_nlhe
    python tests/test_fast_strength.py [--n 20]
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack.cards import card_tools
from deepstack.cards import evaluator
from deepstack import settings


def random_river() -> torch.Tensor:
    cards = random.sample(range(settings.card_count), 5)
    return card_tools.canonicalize_board(torch.tensor(cards, dtype=torch.long))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=17)
    args = ap.parse_args()
    random.seed(args.seed)

    checked = 0
    for i in range(args.n):
        board = random_river()
        ranks = evaluator.batch_eval(board)
        ref = evaluator._river_strength_from_ranks(board, ranks)
        fast = evaluator._river_strength_sorted(board, ranks)
        assert fast is not None, 'fast path unavailable'
        same = torch.equal(fast.cpu(), ref.cpu())
        if not same:
            bad = int((fast.cpu() != ref.cpu()).sum())
            raise AssertionError(
                f'{card_tools.cards_to_string(board)}: {bad} hands differ '
                f'(max|d|={float((fast.cpu()-ref.cpu()).abs().max()):.3e})')
        checked += 1
        if (i + 1) % 5 == 0:
            print(f'  {i + 1}/{args.n} boards bit-identical')

    print(f'ALL PASS ({checked} river boards, exact equality)')
