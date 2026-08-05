#!/usr/bin/env python3
"""Bucket CFV targets must be range-weighted means, not count-means.

The decoder broadcasts one bucket value to every member hand, and the
network's zero-sum layer enforces sum_b r_b * v_b = 0. Those are only
consistent with encoding bucket_v(b) = sum_{h in b} r(h) v(h) / sum_{h in b}
r(h): then sum_b r_b * v_b == sum_h r(h) * v(h) exactly, and solver-exact
zero-sum CFVs stay zero-sum in bucket space. An unweighted count-mean breaks
this identity (the recursive-split range generator concentrates mass on few
hands per bucket), so the net is asked to fit targets that violate its own
output constraint.

Usage:
    cd deepstack_nlhe
    python tests/test_bucket_value_weighting.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.cards.range_generator import RangeGenerator

BOARD = 'AsKh7d2c'


def make_case(seed: int):
    torch.manual_seed(seed)
    board = ct.string_to_board(BOARD)
    rg = RangeGenerator()
    rg.set_board(board)
    rng = torch.zeros(1, ct.HAND_COUNT, dtype=settings.dtype,
                      device=settings.device)
    rg.generate_range(rng)
    valid = ct.get_possible_hand_indexes(board)
    values = torch.randn(1, ct.HAND_COUNT, dtype=settings.dtype,
                         device=settings.device) * valid
    return board, rng, values


def test_inner_product_preserved():
    board, rng, values = make_case(seed=7)
    conv = BucketConversion(bucket_count=settings.bucket_count)
    conv.set_board(board)

    bucket_range = conv.card_range_to_bucket_range(rng)
    bucket_value = conv.card_value_to_bucket_value(values, rng)

    hand_ip = float((rng * values).sum())
    bucket_ip = float((bucket_range * bucket_value).sum())
    assert abs(bucket_ip - hand_ip) < 1e-4 * max(1.0, abs(hand_ip)), (
        f'bucket encoding must preserve the range-value inner product '
        f'(zero-sum layer compatibility): hands {hand_ip:.6f} vs buckets '
        f'{bucket_ip:.6f}')
    print(f'PASS inner product preserved ({hand_ip:.6f} == {bucket_ip:.6f})')


def test_zero_mass_buckets_finite():
    board, rng, values = make_case(seed=11)
    # Wipe most of the range: many buckets get zero mass but stay possible.
    flat = rng.clone()
    nz = flat[0].nonzero().squeeze(1)
    flat[0, nz[10:]] = 0.0
    conv = BucketConversion(bucket_count=settings.bucket_count)
    conv.set_board(board)
    out = conv.card_value_to_bucket_value(values, flat)
    assert bool(torch.isfinite(out).all()), (
        'bucket values must stay finite for zero-mass buckets')
    print('PASS zero-mass buckets produce finite values')


def main():
    test_inner_product_preserved()
    test_zero_mass_buckets_finite()
    print('ALL PASS')


if __name__ == '__main__':
    main()
