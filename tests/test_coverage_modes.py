"""Assignment modes where every board reaches every bucket."""

import os
import sys

import pytest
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


# ---------------------------------------------------------------------------
# settings.bucket_scheme: ONE switch, read by the bucketize step and by
# inference (both go through bucketer.compute_buckets). Without it, training
# data bucketized under one scheme and play under another produces
# well-formed, meaningless output with no error anywhere.
# ---------------------------------------------------------------------------

_SCHEME_BOARDS = ['Kd8s3h2c', 'AhAdAc2s', '7c7d2h9s', '2s3h7hQh']


def _fresh(scheme, monkeypatch):
    from deepstack.buckets import bucket_conversion
    monkeypatch.setattr(settings, 'bucket_scheme', scheme)
    bucketer._BUCKET_CACHE.clear()
    bucket_conversion._BUCKET_CONVERSION_CACHE.clear()


def test_default_scheme_leaves_compute_buckets_unchanged(monkeypatch):
    """The default must be a no-op: identical output to the pre-switch code.

    The reference is the global-centroid path itself (table lookup included),
    called directly — so this fails if the dispatch ever routes 'global'
    anywhere else.
    """
    import torch as _torch

    assert settings.bucket_scheme == 'global', 'default must stay global'
    for board_str in _SCHEME_BOARDS:
        board = card_tools.canonicalize_board(
            card_tools.string_to_board(board_str))
        street = card_tools.board_to_street(board)
        reference = bucketer._compute_buckets_global(
            board,
            _torch.full((card_tools.HAND_COUNT,), -1, dtype=_torch.long),
            street)

        _fresh('global', monkeypatch)
        got = bucketer.compute_buckets(board)

        assert _torch.equal(got, reference), board_str


def test_rank_scheme_changes_assignment_to_full_coverage(monkeypatch):
    board = card_tools.canonicalize_board(
        card_tools.string_to_board(_SCHEME_BOARDS[0]))
    k = settings.bucket_count

    _fresh('global', monkeypatch)
    global_buckets = bucketer.compute_buckets(board)
    _fresh('rank', monkeypatch)
    rank_buckets = bucketer.compute_buckets(board)

    assert torch.unique(global_buckets[global_buckets >= 0]).numel() < k
    assert torch.unique(rank_buckets[rank_buckets >= 0]).numel() == k
    assert not torch.equal(global_buckets, rank_buckets)
    # Same hands are playable either way — only their labels changed.
    assert torch.equal(global_buckets >= 0, rank_buckets >= 0)


def test_scheme_is_part_of_the_bucket_cache_key(monkeypatch):
    """Switching scheme mid-process must not serve the previous answer."""
    board = card_tools.canonicalize_board(
        card_tools.string_to_board(_SCHEME_BOARDS[1]))

    monkeypatch.setattr(settings, 'bucket_scheme', 'global')
    bucketer._BUCKET_CACHE.clear()
    first = bucketer.compute_buckets(board)          # populates the cache
    monkeypatch.setattr(settings, 'bucket_scheme', 'rank')
    second = bucketer.compute_buckets(board)         # must NOT hit it

    assert not torch.equal(first, second)


def test_conversion_matrices_follow_the_scheme(monkeypatch):
    """BucketConversion caches by board and k; the scheme belongs in that key
    too, or inference silently reuses the other scheme's matrices."""
    from deepstack.buckets.bucket_conversion import BucketConversion

    board = card_tools.canonicalize_board(
        card_tools.string_to_board(_SCHEME_BOARDS[2]))
    k = settings.bucket_count

    _fresh('global', monkeypatch)
    conv = BucketConversion(bucket_count=k)
    conv.set_board(board)
    global_mask = conv.get_possible_bucket_mask()

    monkeypatch.setattr(settings, 'bucket_scheme', 'rank')
    conv = BucketConversion(bucket_count=k)
    conv.set_board(board)
    rank_mask = conv.get_possible_bucket_mask()

    assert float(global_mask.sum()) < k
    assert float(rank_mask.sum()) == k


def test_unknown_scheme_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, 'bucket_scheme', 'rank1000')  # bench's name
    bucketer._BUCKET_CACHE.clear()
    with pytest.raises(ValueError, match='Unknown settings.bucket_scheme'):
        bucketer.compute_buckets(card_tools.string_to_board(_SCHEME_BOARDS[0]))
