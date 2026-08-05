"""Assignment modes where every board reaches every bucket."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools, evaluator
from deepstack.buckets import bucketer
from deepstack.buckets import coverage_modes

_BOARD = 'Kd8s3h2c'


def _valid(board):
    return card_tools.get_possible_hand_indexes(board) > 0


def test_rank_buckets_populate_every_bucket():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count

    buckets = coverage_modes.rank_buckets(board, k)

    used = torch.unique(buckets[buckets >= 0])
    assert used.numel() == k, f'{used.numel()} of {k} buckets populated'
    assert int(used.min()) == 0 and int(used.max()) == k - 1


def test_rank_buckets_mark_impossible_hands():
    board = card_tools.string_to_board(_BOARD)
    buckets = coverage_modes.rank_buckets(board, settings.bucket_count)
    valid = _valid(board)

    assert (buckets[~valid] == -1).all()
    assert (buckets[valid] >= 0).all()


def test_rank_buckets_are_monotone_in_hand_strength():
    """Bucket index must track strength, or the index means nothing across
    boards — the failure that made per-board k-means unusable before."""
    board = card_tools.string_to_board(_BOARD)
    buckets = coverage_modes.rank_buckets(board, settings.bucket_count)
    valid = _valid(board)
    strength = evaluator.batch_hand_strength(board).to(settings.device)

    b = buckets[valid].to(torch.float32)
    s = strength[valid]
    correlation = torch.corrcoef(torch.stack([b, s]))[0, 1].item()
    assert correlation > 0.99, f'rank/strength correlation {correlation:.4f}'


def test_balanced_buckets_populate_every_bucket():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count
    centroids = bucketer.load_centroids(settings.TURN)

    buckets = coverage_modes.balanced_buckets(board, k, centroids)

    used = torch.unique(buckets[buckets >= 0])
    assert used.numel() == k, f'{used.numel()} of {k} buckets populated'
    assert (buckets[~_valid(board)] == -1).all()


def test_balanced_buckets_respect_the_quota():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count
    centroids = bucketer.load_centroids(settings.TURN)

    buckets = coverage_modes.balanced_buckets(board, k, centroids)

    counts = torch.bincount(buckets[buckets >= 0], minlength=k)
    n_valid = int(_valid(board).sum())
    quota = -(-n_valid // k)  # ceil
    assert int(counts.max()) <= quota
    assert int(counts.min()) >= 1
