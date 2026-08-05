"""The bucketing floor is the error a perfect network cannot avoid."""

import os
import sys

import numpy as np
import pytest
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


# Same four turn boards tests/test_bucketing_consistency.py uses for its own
# >0.80 calibration point, reused here so widening the fixture below (fix
# round 1) doesn't require hand-picking board textures a second time.
_CONSISTENCY_TURN_BOARDS = [torch.tensor(b, dtype=torch.long) for b in
                           ([51, 47, 43, 2], [10, 23, 35, 40],
                            [3, 19, 28, 33], [7, 11, 24, 38])]


def test_cross_board_consistency_is_high_for_the_global_scheme():
    """Bucket b must mean the same strength on every board — the network
    has no board input. The current global clustering is built for this, so
    it is the calibration point for the metric itself.

    Fix round 1: the original 3-board fixture gave n_pairs=1 (per-board
    coverage is sparse by construction — only ~50-160 of 1000 global buckets
    are ever populated on one board, see board_coverage — so two boards of
    differing texture can easily share fewer than the 8-bucket floor the
    metric requires to compare them at all). `n_pairs >= 1` on that fixture
    cannot distinguish the real implementation from a broken one that stops
    enumerating pairs after the first qualifying one — both report exactly
    1 there. Widened to 7 boards (the original 3 plus the 4 above): the real
    implementation finds n_pairs=12 of the 21 possible pairs, so a
    stop-after-first-match bug (n_pairs=1) is now cleanly separable from
    correct behavior. See test_pairwise_consistency_* below for a unit-level
    test of that same counting/thresholding logic that does not depend on
    real board data at all.
    """
    boards = ([card_tools.string_to_board(s) for s in
              ('Kd8s3h2c', '7h7d2c9s', 'AhTh4d5c')] + _CONSISTENCY_TURN_BOARDS)

    out = abstraction.cross_board_consistency(boards, settings.bucket_count)

    # 8 is comfortably below the measured 12 (of 21 possible pairs) and far
    # above anything a stop-at-first-match enumeration bug can reach (1).
    assert out['n_pairs'] >= 8, (
        f"expected most of the 21 possible pairs to clear the shared-bucket "
        f"floor, got only {out['n_pairs']}")
    assert out['mean_pearson'] > 0.5, (
        f"global buckets should be board-consistent, got "
        f"{out['mean_pearson']:.3f}")


def test_pairwise_consistency_counts_pairs_and_respects_shared_floor():
    """Unit-test the pairing-and-threshold loop directly, on hand-built
    profile arrays with known NaN patterns — no real board, no centroid, no
    dependency on how many buckets happen to be populated today. This keeps
    working across a re-fit of the bucketing scheme (which changes the real
    n_pairs/mean_pearson numbers above) and is what actually catches a
    stop-after-first-qualifying-pair regression: that bug reports n_pairs=1
    on any input with 2+ qualifying pairs, including this one (3).
    """
    # A and B agree exactly over indices 0..9 (10 >= 8 shared -> qualifies,
    # corr = 1.0). C is the exact negation of A over the same 10 indices
    # (also qualifies: corr = -1.0 against both A and B). D's support
    # (indices 10, 11) is disjoint from A/B/C's (0..9), so every pair
    # touching D shares 0 buckets and is excluded.
    # Expected: 3 qualifying pairs (AB, AC, BC), 3 excluded (AD, BD, CD),
    # mean_pearson = (1 - 1 - 1) / 3.
    bucket_count = 12
    a = np.full(bucket_count, np.nan)
    a[0:10] = np.arange(10, dtype=np.float64)
    b = a.copy()
    c = -a
    d = np.full(bucket_count, np.nan)
    d[10:12] = [1.0, 2.0]

    out = abstraction._pairwise_consistency([a, b, c, d])

    assert out['n_pairs'] == 3, (
        f"expected exactly the 3 pairs with >=8 shared buckets (AB, AC, BC), "
        f"got {out['n_pairs']}")
    assert out['mean_pearson'] == pytest.approx(-1.0 / 3.0, abs=1e-9)


def test_pairwise_consistency_excludes_pairs_below_the_shared_floor():
    """Exactly 8 shared buckets qualifies a pair; 7 does not — pins down the
    boundary that "two buckets in common cannot say anything about
    agreement" is actually enforcing, independent of real board data."""
    below = np.full(10, np.nan)
    below[:7] = np.arange(7, dtype=np.float64)
    below_partner = below * 2.0  # perfectly correlated where shared, only 7 shared

    at = np.full(10, np.nan)
    at[:8] = np.arange(8, dtype=np.float64)
    at_partner = at * 2.0  # perfectly correlated, 8 shared

    out_below = abstraction._pairwise_consistency([below, below_partner])
    out_at = abstraction._pairwise_consistency([at, at_partner])

    assert out_below['n_pairs'] == 0
    assert out_at['n_pairs'] == 1
    assert out_at['mean_pearson'] == pytest.approx(1.0, abs=1e-9)
