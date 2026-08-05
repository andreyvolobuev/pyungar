"""The bucketing floor is the error a perfect network cannot avoid."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.eval import abstraction


def _fixture(board):
    conv = BucketConversion(bucket_count=settings.bucket_count)
    conv.set_board(board)
    mask = card_tools.get_possible_hand_indexes(board)
    ranges = torch.stack([card_tools.get_uniform_range(board)] * 2)
    return conv, mask, ranges


def test_constant_values_have_zero_floor():
    """Every hand sharing one value is representable by any bucketing."""
    board = card_tools.string_to_board('Kd8s3h2c')
    conv, mask, ranges = _fixture(board)
    cfvs = torch.stack([mask * 7.0, mask * -7.0])

    out = abstraction.sample_floor(conv, board, ranges, cfvs, pot=600.0)

    assert out['mae'] < 1e-5, f"expected 0, got {out['mae']}"


def test_hand_dependent_values_have_positive_floor():
    """Values that vary inside a bucket cannot survive the round trip."""
    board = card_tools.string_to_board('Kd8s3h2c')
    conv, mask, ranges = _fixture(board)
    varying = torch.arange(card_tools.HAND_COUNT, dtype=settings.dtype,
                           device=settings.device) * mask
    cfvs = torch.stack([varying, -varying])

    out = abstraction.sample_floor(conv, board, ranges, cfvs, pot=600.0)

    assert out['mae'] > 0.0
    assert out['n_hands'] == int(mask.sum().item())


def test_coverage_reports_reachable_buckets():
    board = card_tools.string_to_board('Kd8s3h2c')

    out = abstraction.board_coverage(board, settings.bucket_count)

    assert 0 < out['distinct'] <= settings.bucket_count
    assert out['max_hands_per_bucket'] >= 1
    assert out['n_hands'] == int(
        card_tools.get_possible_hand_indexes(board).sum().item())


def test_cross_board_consistency_is_high_for_the_global_scheme():
    """Bucket b must mean the same strength on every board — the network
    has no board input. The current global clustering is built for this, so
    it is the calibration point for the metric itself."""
    boards = [card_tools.string_to_board(s) for s in
              ('Kd8s3h2c', '7h7d2c9s', 'AhTh4d5c')]

    out = abstraction.cross_board_consistency(boards, settings.bucket_count)

    # NOT `== 3`: per-board coverage is sparse by construction (only ~50-160
    # of 1000 global buckets are ever populated on one board — see
    # board_coverage), so two boards of arbitrary/differing texture can easily
    # share fewer than the 8-bucket floor the metric requires to compare them
    # at all (observed here: 'Kd8s3h2c'/'7h7d2c9s' share 6, '7h7d2c9s'/
    # 'AhTh4d5c' share 1, only 'Kd8s3h2c'/'AhTh4d5c' clears it with 11). That
    # is the metric correctly declining to compare boards it has no shared
    # basis for, not a defect — the real invariant is that whichever pairs
    # DO clear the floor must be highly correlated.
    assert out['n_pairs'] >= 1, "no board pair shared enough buckets to compare"
    assert out['mean_pearson'] > 0.5, (
        f"global buckets should be board-consistent, got "
        f"{out['mean_pearson']:.3f}")
