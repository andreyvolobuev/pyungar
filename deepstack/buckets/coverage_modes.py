"""Bucket assignments where every board populates every bucket.

The default global clustering fixes each bucket's meaning in feature space,
so a board only reaches the centroids its own hands sit near — measured at
52-162 of 1000, with up to 159 hands forced to share one value. These two
modes trade that fixed absolute meaning for full coverage:

    rank_buckets      equal-population quantiles of hand strength on this
                      board. Exactly one bucket per ~1.2 hands, so the
                      round-trip through bucket space loses almost nothing.
                      Bucket b means "the b-th strength quantile HERE",
                      which is comparable across boards in rank but not in
                      absolute equity.

    balanced_buckets  keeps the global centroids and assigns hands under a
                      per-bucket quota so none stays empty. This does NOT
                      make it "closer to the original meaning" -- measured
                      on a 12-board turn panel: only ~6-14% of hands per
                      board (1195/13536, ~9% overall) land on their actual
                      nearest centroid, the rest sitting at several times
                      (roughly 3x-11x, mean, per board) that distance, and
                      its cross-board consistency is measurably worse than
                      rank_buckets's even though both reach full coverage
                      (0.9663 vs 0.9920 mean Pearson, 66/66 pairs both).
                      rank_buckets dominates it on both axes measured so
                      far. balanced_buckets is kept as a documented
                      negative result / measured alternative, not a
                      recommended one.

Neither is free: see cross_board_consistency in deepstack/eval/abstraction.py
for the metric that prices what full coverage gives up. The numbers quoted
here are reproducible with

    PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn \\
        --schemes baseline,rank1000,balanced1000
"""

import numpy as np
import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator

HC = card_tools.HAND_COUNT


def _valid_indices(board: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(
        card_tools.get_possible_hand_indexes(board) > 0).flatten()


def rank_buckets(board: torch.Tensor, bucket_count: int) -> torch.Tensor:
    """Equal-population strength quantiles; every bucket is populated."""
    out = torch.full((HC,), -1, dtype=torch.long, device=settings.device)
    valid = _valid_indices(board)
    n = int(valid.numel())
    if n == 0:
        return out

    strength = evaluator.batch_hand_strength(board).to(settings.device)[valid]
    # Stable sort so equal-strength hands get consecutive indices rather
    # than an arbitrary interleaving that would differ run to run.
    order = torch.argsort(strength, stable=True)

    # Spread n hands over bucket_count buckets as evenly as the counts allow.
    # With n >= bucket_count every bucket receives at least one hand.
    positions = torch.arange(n, device=settings.device, dtype=torch.long)
    assigned = (positions * bucket_count) // max(n, 1)
    assigned.clamp_(max=bucket_count - 1)

    out[valid[order]] = assigned
    return out


def balanced_buckets(board: torch.Tensor, bucket_count: int,
                     centroids: np.ndarray) -> torch.Tensor:
    """Nearest-centroid assignment under a per-bucket quota.

    A single unconstrained nearest-first pass -- take the globally closest
    (hand, bucket) pairs first, capped only by an overall per-bucket quota --
    does NOT reach every bucket. Measured on 'Kd8s3h2c': this board's 1128
    valid hands have only 48 distinct *nearest* centroids among the 1000
    global ones (their CDF features all sit in the same neighbourhood of
    feature space), so an unconstrained pass fills whichever ~565 centroids
    are jointly closest to *someone* and never touches the rest, even though
    no bucket individually exceeds quota.

    The fix is to fill in capacity ROUNDS: round r gives every bucket at
    most one more hand, so no bucket can take a second hand before every
    other bucket has its first. Within a round, (hand, bucket) pairs are
    still taken in increasing EMD distance, so each hand still goes to the
    nearest centroid the round allows. Since every hand can pair with every
    bucket (the distance matrix is dense) and n >= bucket_count, round 0 is
    guaranteed to reach all bucket_count buckets; later rounds only place
    the hands round 0 couldn't fit, respecting the same quota.

    Full coverage is not free, and it is not "closer to the original
    meaning" than rank_buckets either -- measured on a 12-board turn
    panel: forcing every bucket to be non-empty this way
    means only ~6-14% of hands per board (~9% overall, 1195/13536) reach
    their true nearest centroid; the rest are pushed to a bucket several
    times (roughly 3x-11x, mean, per board) farther away because their
    preferred centroid was already at quota. Cross-board consistency pays
    for this too: this mode scores 0.9663 mean Pearson against
    rank_buckets's 0.9920, both at full 66/66 pair coverage. rank_buckets
    currently dominates this mode on both the nearest-centroid-fidelity
    axis and the cross-board-consistency axis; this function is kept as a
    measured, documented alternative rather than a recommended one.
    """
    from deepstack.buckets.bucketer import _build_strength_cdfs

    out = torch.full((HC,), -1, dtype=torch.long, device=settings.device)
    valid = _valid_indices(board)
    n = int(valid.numel())
    if n == 0:
        return out

    features = _build_strength_cdfs(board, valid.cpu().numpy())  # (n, n_bins)
    # Earth-mover distance between CDFs is the L1 gap between them, which is
    # what the global k-means minimizes — keep the same measure here.
    distances = np.abs(features[:, None, :] - centroids[None, :, :]).mean(axis=2)

    quota = -(-n // bucket_count)  # ceil
    taken = np.zeros(bucket_count, dtype=np.int32)
    assigned = np.full(n, -1, dtype=np.int64)
    hand_free = np.ones(n, dtype=bool)

    order = np.argsort(distances, axis=None)
    hand_idx, bucket_idx = np.unravel_index(order, distances.shape)
    hand_idx = hand_idx.tolist()
    bucket_idx = bucket_idx.tolist()

    n_assigned = 0
    for _round in range(quota):
        if n_assigned == n:
            break
        filled_this_round = np.zeros(bucket_count, dtype=bool)
        filled_count = 0
        for hand, bucket in zip(hand_idx, bucket_idx):
            if not hand_free[hand]:
                continue
            if filled_this_round[bucket] or taken[bucket] >= quota:
                continue
            assigned[hand] = bucket
            hand_free[hand] = False
            taken[bucket] += 1
            filled_this_round[bucket] = True
            n_assigned += 1
            filled_count += 1
            if n_assigned == n or filled_count == bucket_count:
                break

    out[valid] = torch.from_numpy(assigned).to(settings.device)
    return out
