"""run_match scoreboard must credit each PLAYER, not each SEAT.

Bug being fixed: with alternate=True, odd hands seat player1 in P2 — their
profit is run_hand's second return value. The old code subtracted instead
(`total_p1 -= p2_profit`), which by zero-sum equals adding the OPPONENT's
profit, so every odd hand moved player1's total the wrong way. Per-hand
result lines were right; only the aggregates (and the final win rate the
human sees) lied.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack.play import game_manager


def test_alternating_totals_follow_the_player_not_the_seat(monkeypatch):
    # Seat P1 always wins 500, whoever sits there. Over two alternating
    # hands each player sits in P1 once, so both totals must be zero.
    monkeypatch.setattr(game_manager, 'run_hand',
                        lambda p1, p2, h=0, verbose=True: (500, -500))
    total_p1, total_p2 = game_manager.run_match(
        object(), object(), num_hands=2, verbose=False, alternate=True)
    assert total_p1 == 0
    assert total_p2 == 0


def test_alternating_totals_track_a_seat_p2_winner(monkeypatch):
    # Seat P2 always wins 300. player1 sits P2 on odd hands only, so after
    # two hands player1 is exactly even, not -600 or +600.
    monkeypatch.setattr(game_manager, 'run_hand',
                        lambda p1, p2, h=0, verbose=True: (-300, 300))
    total_p1, total_p2 = game_manager.run_match(
        object(), object(), num_hands=2, verbose=False, alternate=True)
    assert total_p1 == 0
    assert total_p2 == 0


def test_no_alternate_accumulates_directly(monkeypatch):
    monkeypatch.setattr(game_manager, 'run_hand',
                        lambda p1, p2, h=0, verbose=True: (200, -200))
    total_p1, total_p2 = game_manager.run_match(
        object(), object(), num_hands=3, verbose=False, alternate=False)
    assert total_p1 == 600
    assert total_p2 == -600
