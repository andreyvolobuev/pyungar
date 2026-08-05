#!/usr/bin/env python3
"""Bucket-table correctness: suit-covariance of assignments and exactness of
the canonical-table lookup path.

1. Covariance (no table needed): for a random raw board B with canonical
   representative C and hand permutation sigma (B -> C), the directly
   computed assignments must satisfy  buckets_B[i] == buckets_C[idx(sigma h_i)].
   This is the identity the lookup path relies on.
2. End-to-end (only if the street's table file exists): compute_buckets
   (table path) must equal the direct CDF computation for random raw boards.

Usage:
    cd deepstack_nlhe
    python tests/test_bucket_table.py [--street turn] [--n 3]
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
from deepstack.buckets import bucketer

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}


def _random_board(street: int) -> torch.Tensor:
    n = settings.board_cards_cumulative[street]
    cards = random.sample(range(settings.card_count), n)
    return card_tools.canonicalize_board(torch.tensor(cards, dtype=torch.long))


def _direct(board: torch.Tensor, street: int) -> torch.Tensor:
    buckets = torch.full((card_tools.HAND_COUNT,), -1, dtype=torch.long)
    return bucketer._compute_buckets_global_direct(board, buckets, street)


def test_covariance(street: int, n: int) -> None:
    for t in range(n):
        board = _random_board(street)
        key, perm_idx = card_tools.suit_canonical_perm(board)
        canon = torch.tensor(key, dtype=torch.long)
        hand_perm = card_tools.hand_suit_perm_table()[perm_idx]

        b_raw = _direct(board, street)
        b_canon = _direct(canon, street)
        mapped = b_canon[hand_perm]
        same = torch.equal(b_raw, mapped)
        assert same, (
            f'covariance violated on {card_tools.cards_to_string(board)} '
            f'(canonical {card_tools.cards_to_string(canon)}): '
            f'{int((b_raw != mapped).sum())} mismatched hands')
        print(f'PASS covariance {t + 1}/{n}: '
              f'{card_tools.cards_to_string(board)} == sigma('
              f'{card_tools.cards_to_string(canon)})')


def test_table_lookup(street: int, n: int) -> None:
    if not os.path.exists(bucketer.bucket_table_path(street)):
        print(f'SKIP table lookup (no table at '
              f'{bucketer.bucket_table_path(street)})')
        return
    for t in range(n):
        board = _random_board(street)
        via_table = torch.full((card_tools.HAND_COUNT,), -1, dtype=torch.long)
        via_table = bucketer._table_lookup(board, street, via_table)
        assert via_table is not None, 'table row missing for canonical board'
        direct = _direct(board, street)
        assert torch.equal(via_table, direct), (
            f'table lookup != direct on {card_tools.cards_to_string(board)}: '
            f'{int((via_table != direct).sum())} mismatched hands')
        print(f'PASS table lookup {t + 1}/{n}: '
              f'{card_tools.cards_to_string(board)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--street', choices=sorted(_STREETS), default='turn')
    p.add_argument('--n', type=int, default=3)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()
    random.seed(args.seed)
    street = _STREETS[args.street]
    test_covariance(street, args.n)
    test_table_lookup(street, args.n)
    print('ALL PASS')
