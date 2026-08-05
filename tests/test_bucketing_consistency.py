"""Regression tests for board-CONSISTENT bucketing (global clustering).

The original per-board k-means assigned bucket labels in arbitrary kmeans++
order, so the same index meant unrelated hand strength on different boards
(cross-board correlation ~0). Since the value network's input does not include
the board, that made the bucket_range -> bucket_cfv target ill-posed.

Global clustering fixes this: one fixed set of centroids is fit once, and every
board assigns its hands to the *nearest* global centroid. Therefore index `b`
means "the same strategic cluster" on every board, and the cross-board
correlation of (bucket index -> mean hand strength) must be HIGH.
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer
from deepstack.cards import evaluator


def _profile(board, k):
    """index 0..k-1 -> mean hand strength of hands assigned to that bucket."""
    bk = bucketer.compute_buckets(board).cpu().numpy()
    st = evaluator.batch_hand_strength(board).detach().cpu().numpy()
    valid = bk >= 0
    labels, strengths = bk[valid], st[valid]
    prof = np.full(k, np.nan)
    for b in np.unique(labels):
        prof[b] = strengths[labels == b].mean()
    return prof


def _mean_cross_board_pearson(boards, k):
    profs = [_profile(b, k) for b in boards]
    rs = []
    for i in range(len(profs)):
        for j in range(i + 1, len(profs)):
            a, b = profs[i], profs[j]
            ok = ~(np.isnan(a) | np.isnan(b))
            if ok.sum() >= 8:
                rs.append(np.corrcoef(a[ok], b[ok])[0, 1])
    return float(np.mean(rs)), len(rs)


def _mk(cards):
    return torch.tensor(cards, dtype=torch.long)


TURN_BOARDS = [_mk(b) for b in [[51, 47, 43, 2], [10, 23, 35, 40],
                                [3, 19, 28, 33], [7, 11, 24, 38]]]
FLOP_BOARDS = [_mk(b) for b in [[51, 47, 43], [10, 23, 35],
                                [3, 19, 28], [7, 11, 24]]]


def test_turn_buckets_are_board_consistent():
    """Same bucket index must map to similar strength across turn boards."""
    bucketer.reset_centroid_cache()
    k = settings.bucket_count
    mean_r, n = _mean_cross_board_pearson(TURN_BOARDS, k)
    print(f"turn cross-board mean pearson = {mean_r:.3f} over {n} pairs")
    # Per-board k-means gave ~0.09 here; global clustering must be far higher.
    assert mean_r > 0.80, f"turn buckets not board-consistent: r={mean_r:.3f}"


def test_flop_buckets_are_board_consistent():
    bucketer.reset_centroid_cache()
    k = settings.bucket_count
    mean_r, n = _mean_cross_board_pearson(FLOP_BOARDS, k)
    print(f"flop cross-board mean pearson = {mean_r:.3f} over {n} pairs")
    assert mean_r > 0.80, f"flop buckets not board-consistent: r={mean_r:.3f}"


def test_labels_in_range_and_deterministic():
    board = TURN_BOARDS[0]
    bucketer.reset_centroid_cache()
    a = bucketer.compute_buckets(board).clone()
    bucketer._BUCKET_CACHE.clear()
    bucketer.reset_centroid_cache()
    b = bucketer.compute_buckets(board).clone()
    assert torch.equal(a, b), "compute_buckets must be deterministic"
    valid = a[a >= 0]
    assert int(valid.max()) < settings.bucket_count
    assert int(valid.min()) >= 0


if __name__ == "__main__":
    test_labels_in_range_and_deterministic()
    test_turn_buckets_are_board_consistent()
    test_flop_buckets_are_board_consistent()
    print("OK")
