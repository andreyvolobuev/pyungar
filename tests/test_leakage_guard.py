#!/usr/bin/env python3
"""Bucketize must skip raw files whose board is held out as validation.

make_valid_split.py renames a bucketized triple {street}_train_X.* to
{street}_valid_X.*. Re-running bucketize would otherwise re-create the train
copy from the still-present raw file, putting the same board in BOTH train
and valid. The guard must work for every street prefix, not just turn_.

The guard is purely filename-based, so the fixture uses turn-street content
(turn centroids are the only ones fitted in dev environments) under both
turn_ and flop_ style file names.

Usage:
    cd deepstack_nlhe
    python tests/test_leakage_guard.py
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.datagen import data_generation as dg
from deepstack.cards.range_generator import RangeGenerator

BOARD = 'AsKh7d2c'


def make_raw(n: int = 2) -> dict:
    board = ct.canonicalize_board(ct.string_to_board(BOARD))
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, n, ct.HAND_COUNT, dtype=settings.dtype)
    rg.generate_range(rr[0])
    rg.generate_range(rr[1])
    return {
        'board': board.unsqueeze(0).repeat(n, 1),
        'p1_range': rr[0].clone(),
        'p2_range': rr[1].clone(),
        'p1_cfv': torch.randn(n, ct.HAND_COUNT, dtype=settings.dtype),
        'p2_cfv': torch.randn(n, ct.HAND_COUNT, dtype=settings.dtype),
        'pot': torch.full((n,), 1000.0, dtype=settings.dtype),
    }


def check_street_prefix(tmp: str, prefix: str) -> None:
    raw_path = os.path.join(tmp, f'{prefix}_train_0001.raw.pt')
    torch.save(make_raw(), raw_path)
    # Simulate make_valid_split: this board's triple is held out as valid.
    valid_marker = os.path.join(tmp, f'{prefix}_valid_0001.inputs.pt')
    torch.save(torch.zeros(1), valid_marker)

    processed = dg._bucketize_one_file(
        raw_path, settings.bucket_count, verbose=False)
    train_inputs = raw_path[:-len('.raw.pt')] + '.inputs.pt'
    assert processed == 0 and not os.path.exists(train_inputs), (
        f'{prefix}_train raw file with a {prefix}_valid counterpart must be '
        f'skipped (returned {processed}); otherwise the held-out board lands '
        f'in BOTH train and valid')
    print(f'PASS leakage guard holds for prefix {prefix}_')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        check_street_prefix(tmp, 'turn')   # regression: already guarded
        check_street_prefix(tmp, 'flop')   # the fix: street-agnostic guard
    print('ALL PASS')


if __name__ == '__main__':
    main()
