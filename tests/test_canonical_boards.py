"""Tests for suit-isomorphic canonical board enumeration (fit_buckets --all-canonical).

The bucket fit only needs one representative board per suit-isomorphism class:
suit-permuted boards produce identical future-equity CDF feature multisets (poker
hand strength is invariant under permuting suits), so featurizing every raw board
is redundant. Enumerating canonical boards guarantees 100% coverage with no waste.

NOTE: card_tools.canonicalize_board only SORTS; it does not reduce suit
isomorphism. suit_canonical_key is the new, stronger canonicalization used here.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer


def _apply_suit_perm(cards, perm):
    """Relabel suits of each card by perm (a tuple mapping suit->suit)."""
    return [(c // settings.suit_count) * settings.suit_count + perm[c % settings.suit_count]
            for c in cards]


def test_suit_permuted_boards_share_canonical_key():
    # Monotone flop of ranks (0,1,2) on suit 0 vs the same on suit 1 are
    # suit-isomorphic and must collapse to the same canonical key.
    a = card_tools.suit_canonical_key(torch.tensor([0, 4, 8]))
    b = card_tools.suit_canonical_key(torch.tensor([1, 5, 9]))
    assert a == b, f"suit-isomorphic boards differ: {a} != {b}"

    # An arbitrary suit permutation of a board must not change its canonical key.
    board = [0, 5, 10, 7]  # a turn board, mixed suits
    perm = (2, 3, 0, 1)
    permuted = _apply_suit_perm(board, perm)
    assert card_tools.suit_canonical_key(torch.tensor(board)) == \
        card_tools.suit_canonical_key(torch.tensor(permuted))


def test_non_isomorphic_boards_have_different_keys():
    # Monotone (all one suit) vs rainbow (three suits) flops of the same ranks
    # are NOT suit-isomorphic.
    mono = card_tools.suit_canonical_key(torch.tensor([0, 4, 8]))
    rainbow = card_tools.suit_canonical_key(torch.tensor([0, 5, 10]))
    assert mono != rainbow


def test_canonical_flop_count_is_1755():
    boards = bucketer.enumerate_canonical_boards(settings.FLOP)
    keys = {card_tools.suit_canonical_key(b) for b in boards}
    assert len(boards) == len(keys), "enumeration returned duplicate classes"
    assert len(boards) == 1755, f"expected 1755 canonical flops, got {len(boards)}"
    for b in boards:
        assert b.numel() == 3


def test_all_canonical_mode_uses_enumeration_not_sampling(monkeypatch=None):
    # fit_global_buckets(all_canonical=True) must enumerate canonical boards and
    # never fall back to random sampling.
    sampled = {"called": False}
    enum_called = {"called": False}
    orig_sample = bucketer._sample_fit_boards
    orig_enum = bucketer.enumerate_canonical_boards

    def fake_sample(*a, **k):
        sampled["called"] = True
        raise AssertionError("_sample_fit_boards must not be called in all_canonical mode")

    def fake_enum(street):
        enum_called["called"] = True
        # tiny stand-in so the test stays fast (no full 1755-board featurization)
        return [card_tools.canonicalize_board(torch.tensor([51, 47, 43])),
                card_tools.canonicalize_board(torch.tensor([10, 23, 35]))]

    bucketer._sample_fit_boards = fake_sample
    bucketer.enumerate_canonical_boards = fake_enum
    try:
        centroids = bucketer.fit_global_buckets(
            settings.FLOP, all_canonical=True, k=16, max_iters=3,
            save=False, verbose=False)
    finally:
        bucketer._sample_fit_boards = orig_sample
        bucketer.enumerate_canonical_boards = orig_enum

    assert enum_called["called"], "enumerate_canonical_boards was not used"
    assert not sampled["called"]
    assert centroids.shape[0] == 16


if __name__ == "__main__":
    test_suit_permuted_boards_share_canonical_key()
    test_non_isomorphic_boards_have_different_keys()
    test_canonical_flop_count_is_1755()
    test_all_canonical_mode_uses_enumeration_not_sampling()
    print("OK")
