"""How much accuracy a bucketing scheme throws away, before any training.

The value network predicts BUCKET counterfactual values; the solver consumes
CARD values, obtained by broadcasting each bucket's value back to its member
hands. Any variation between hands sharing a bucket is therefore lost no
matter how good the network is. This module measures exactly that loss, so
candidate bucketing schemes can be ranked against preserved raw samples
without training anything.

The number is NOT comparable to the network's validation loss: that one is
measured in bucket space, where a perfect network scores zero by
construction. These are two separate contributions to the error the solver
actually sees.
"""

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

_HUBER = torch.nn.SmoothL1Loss(reduction='none')


def sample_floor(conv, board: torch.Tensor, ranges: torch.Tensor,
                 cfvs: torch.Tensor, pot: float) -> dict:
    """Round-trip error for one raw sample, in units of the pot.

    Args:
        conv: a BucketConversion already set to ``board``.
        board: (n_board_cards,) long tensor.
        ranges: (2, 1326) card-level ranges, as stored in the raw sample.
        cfvs: (2, 1326) card-level counterfactual values in chips.
        pot: min(bets) for the sample, in chips.

    Returns:
        {'mae', 'huber', 'n_hands'} — mae and huber are pot-normalized.
    """
    mask = card_tools.get_possible_hand_indexes(board)
    valid = mask > 0
    n_hands = int(valid.sum().item())
    if n_hands == 0:
        return {'mae': 0.0, 'huber': 0.0, 'n_hands': 0}

    scale = max(float(pot), 1.0)
    mae_sum = 0.0
    huber_sum = 0.0
    for player in range(settings.player_count):
        true_values = cfvs[player] / scale
        # Exactly the projection bucketize_samples.py applies to targets.
        bucket_values = conv.card_value_to_bucket_value(true_values,
                                                        ranges[player])
        # Exactly what the solver does with a network's output.
        round_tripped = conv.bucket_value_to_card_value(bucket_values)

        error = (round_tripped - true_values)[valid]
        mae_sum += error.abs().mean().item()
        huber_sum += _HUBER(round_tripped[valid],
                            true_values[valid]).mean().item()

    return {
        'mae': mae_sum / settings.player_count,
        'huber': huber_sum / settings.player_count,
        'n_hands': n_hands,
    }


def board_coverage(board: torch.Tensor, bucket_count: int) -> dict:
    """How much of the bucket space this board can actually reach.

    A scheme with 1000 buckets that only ever reaches 82 of them on a given
    board has an effective resolution of 82, and hands crowded into one
    bucket are forced to share a single value.
    """
    buckets = bucketer.compute_buckets(board)
    valid = buckets[buckets >= 0].to(torch.long)
    if valid.numel() == 0:
        return {'distinct': 0, 'max_hands_per_bucket': 0, 'n_hands': 0}
    counts = torch.bincount(valid, minlength=bucket_count)
    populated = counts[counts > 0]
    return {
        'distinct': int(populated.numel()),
        'max_hands_per_bucket': int(populated.max().item()),
        'n_hands': int(valid.numel()),
    }


def _pairwise_consistency(profiles: list, min_shared: int = 8) -> dict:
    """Average Pearson correlation of bucket-index -> strength profiles.

    Split out of cross_board_consistency (fix round 1) so the
    pairing-and-threshold loop itself can be exercised directly, against
    hand-built profile arrays with known NaN patterns, independent of real
    boards/centroids. That independence matters twice over: it keeps working
    across a re-fit of the bucketing scheme (which changes the real
    n_pairs/mean_pearson numbers, but must not change this loop's own
    counting/thresholding behavior), and a real-board fixture sparse enough
    to realistically leave only one or two qualifying pairs cannot, by
    itself, distinguish this loop from a broken variant that stops
    enumerating after the first qualifying pair — both report the same
    single correlation in that case.

    A pair is only scored once at least ``min_shared`` buckets are populated
    (non-NaN) on both boards — two buckets in common cannot say anything
    about agreement.
    """
    import numpy as np

    correlations = []
    for i in range(len(profiles)):
        for j in range(i + 1, len(profiles)):
            a, b = profiles[i], profiles[j]
            shared = ~(np.isnan(a) | np.isnan(b))
            # Two buckets in common cannot say anything about agreement.
            if shared.sum() >= min_shared:
                correlations.append(float(np.corrcoef(a[shared], b[shared])[0, 1]))

    return {
        'mean_pearson': float(np.mean(correlations)) if correlations else float('nan'),
        'n_pairs': len(correlations),
    }


def cross_board_consistency(boards: list, bucket_count: int) -> dict:
    """Does bucket b mean the same hand strength on every board?

    The value network has no board input, so a bucket index is only usable
    if its meaning is board-independent. This is the counterweight to
    sample_floor: a scheme that fills every bucket on every board scores a
    perfect floor by construction, and pays for it here.

    Method (same as tests/test_bucketing_consistency.py): profile each board
    as bucket index -> mean hand strength of its members, then average the
    Pearson correlation over every board pair on their shared buckets (see
    _pairwise_consistency for that second half).
    """
    import numpy as np
    from deepstack.cards import evaluator

    profiles = []
    for board in boards:
        buckets = bucketer.compute_buckets(board).cpu().numpy()
        strengths = evaluator.batch_hand_strength(board).detach().cpu().numpy()
        valid = buckets >= 0
        labels, values = buckets[valid], strengths[valid]
        profile = np.full(bucket_count, np.nan)
        for b in np.unique(labels):
            profile[int(b)] = values[labels == b].mean()
        profiles.append(profile)

    return _pairwise_consistency(profiles)
