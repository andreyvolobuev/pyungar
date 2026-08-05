"""Hand-history replay: full action list -> exact game state (M1).

Conventions under test:
- Players.P1 = dealer/SB (acts first preflop), Players.P2 = BB (acts first postflop).
- Blinds SB=50/BB=100 posted implicitly, stack=20000.
- Raise amounts are cumulative raise-TO totals for the whole hand.
- A betting round closes when bets are equal AND >= 2 actions this round
  (gives BB the option after a limp, matching tree_builder).
- New street: BB acts first, last_full_raise_size resets to BB, acted flags reset.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack import settings
from deepstack.settings import Players
from deepstack.services.bot.hand_replay import replay_hand, ReplayError

FLOP3 = [0, 4, 8]
TURN4 = [0, 4, 8, 12]
RIVER5 = [0, 4, 8, 12, 16]


def a(actor, action, amount=None):
    item = {'actor': actor, 'action': action}
    if amount is not None:
        item['amount'] = amount
    return item


def expect_error(code, board, actions):
    with pytest.raises(ReplayError) as exc_info:
        replay_hand(board, actions)
    assert exc_info.value.code == code, (
        f'expected {code}, got {exc_info.value.code}: {exc_info.value}')


# --- preflop basics ---

def test_empty_history_is_preflop_root():
    state = replay_hand([], [])
    assert state.street == settings.PREFLOP
    assert state.bets == [settings.small_blind, settings.big_blind]
    assert state.current_player == Players.P1
    assert state.num_actions_this_round == 0
    assert state.last_full_raise_size == settings.big_blind
    assert state.acted_since_last_full_raise == [False, False]
    assert not state.hand_finished
    assert not state.all_in


def test_sb_limp_gives_bb_option():
    state = replay_hand([], [a(Players.P1, 'call')])
    assert state.street == settings.PREFLOP
    assert state.bets == [100, 100]
    assert state.current_player == Players.P2
    assert state.num_actions_this_round == 1
    assert not state.hand_finished


def test_limp_and_check_close_preflop():
    state = replay_hand(FLOP3, [a(Players.P1, 'call'), a(Players.P2, 'check')])
    assert state.street == settings.FLOP
    assert state.bets == [100, 100]
    assert state.current_player == Players.P2
    assert state.num_actions_this_round == 0
    assert state.last_full_raise_size == settings.big_blind
    assert state.acted_since_last_full_raise == [False, False]
    assert not state.hand_finished


# --- raise-to semantics and min-raise rules ---

def test_raise_to_semantics():
    state = replay_hand([], [a(Players.P1, 'raise', 300)])
    assert state.bets == [300, 100]
    assert state.current_player == Players.P2
    assert state.num_actions_this_round == 1
    assert state.last_full_raise_size == 200
    assert state.acted_since_last_full_raise == [True, False]


def test_min_raise_violation_rejected():
    # After raise-to 300 (raise size 200), a re-raise must be at least to 500.
    expect_error('illegal_action', [],
                 [a(Players.P1, 'raise', 300), a(Players.P2, 'raise', 450)])


def test_min_reraise_accepted():
    state = replay_hand([], [a(Players.P1, 'raise', 300), a(Players.P2, 'raise', 500)])
    assert state.bets == [300, 500]
    assert state.last_full_raise_size == 200
    assert state.acted_since_last_full_raise == [False, True]


def test_all_in_below_min_raise_is_legal_short_all_in():
    # P1 raise-to 19950 (full raise, size 19850). P2 all-in to 20000 is a
    # short all-in (size 50 < 19850): legal, but does NOT count as a full
    # raise -> lfrs unchanged, P1's acted flag not reset.
    state = replay_hand([], [a(Players.P1, 'raise', 19950),
                             a(Players.P2, 'raise', 20000)])
    assert state.bets == [19950, 20000]
    assert state.last_full_raise_size == 19850
    assert state.acted_since_last_full_raise == [True, True]
    assert state.current_player == Players.P1


def test_full_raise_resets_acted_flags():
    state = replay_hand([], [a(Players.P1, 'raise', 300),
                             a(Players.P2, 'raise', 900)])
    assert state.last_full_raise_size == 600
    assert state.acted_since_last_full_raise == [False, True]


# --- fold ---

def test_fold_finishes_hand():
    state = replay_hand([], [a(Players.P1, 'fold')])
    assert state.hand_finished
    assert not state.all_in


def test_action_after_fold_rejected():
    expect_error('illegal_action', [],
                 [a(Players.P1, 'fold'), a(Players.P2, 'call')])


# --- actor and action legality ---

def test_wrong_actor_rejected():
    expect_error('wrong_actor', [], [a(Players.P2, 'call')])


def test_wrong_actor_postflop_rejected():
    # Postflop BB (P2) acts first.
    expect_error('wrong_actor', FLOP3,
                 [a(Players.P1, 'call'), a(Players.P2, 'check'),
                  a(Players.P1, 'check')])


def test_check_facing_bet_rejected():
    expect_error('illegal_action', [], [a(Players.P1, 'check')])


def test_raise_not_above_opponent_bet_rejected():
    expect_error('illegal_action', [], [a(Players.P1, 'raise', 100)])


def test_raise_above_stack_rejected():
    expect_error('illegal_action', [], [a(Players.P1, 'raise', 20050)])


def test_raise_non_integer_rejected():
    expect_error('illegal_action', [], [a(Players.P1, 'raise', 300.5)])


def test_raise_without_amount_rejected():
    expect_error('illegal_action', [], [a(Players.P1, 'raise')])


# --- board / street consistency ---

def test_board_while_preflop_open_rejected():
    expect_error('board_mismatch', FLOP3, [a(Players.P1, 'call')])


def test_bad_board_count_rejected():
    expect_error('board_mismatch', [0], [])
    expect_error('board_mismatch', [0, 4], [])
    expect_error('board_mismatch', [0, 4, 8, 12, 16, 20], [])


def test_missing_board_for_street_rejected():
    # Preflop closed -> flop street, but no board cards supplied.
    expect_error('board_mismatch', [],
                 [a(Players.P1, 'call'), a(Players.P2, 'check'),
                  a(Players.P2, 'check')])


# --- all-in runout ---

def test_all_in_call_is_runout():
    actions = [a(Players.P1, 'raise', 20000), a(Players.P2, 'call')]
    for board in ([], FLOP3, TURN4, RIVER5):
        state = replay_hand(board, actions)
        assert state.all_in
        assert state.hand_finished
        assert state.bets == [20000, 20000]


def test_all_in_runout_bad_board_rejected():
    expect_error('board_mismatch', [0, 4],
                 [a(Players.P1, 'raise', 20000), a(Players.P2, 'call')])


# --- multi-street ---

def test_river_check_through_finishes_hand():
    actions = [
        a(Players.P1, 'call'), a(Players.P2, 'check'),   # preflop
        a(Players.P2, 'check'), a(Players.P1, 'check'),  # flop
        a(Players.P2, 'check'), a(Players.P1, 'check'),  # turn
        a(Players.P2, 'check'), a(Players.P1, 'check'),  # river
    ]
    state = replay_hand(RIVER5, actions)
    assert state.street == settings.RIVER
    assert state.hand_finished
    assert not state.all_in


def test_full_hand_to_river_decision():
    actions = [
        a(Players.P1, 'raise', 300), a(Players.P2, 'call'),      # preflop
        a(Players.P2, 'check'), a(Players.P1, 'raise', 600),     # flop
        a(Players.P2, 'call'),
        a(Players.P2, 'check'), a(Players.P1, 'check'),          # turn
        a(Players.P2, 'raise', 1200),                            # river
    ]
    state = replay_hand(RIVER5, actions)
    assert state.street == settings.RIVER
    assert state.bets == [600, 1200]
    assert state.current_player == Players.P1
    assert state.num_actions_this_round == 1
    assert state.last_full_raise_size == 600
    assert state.acted_since_last_full_raise == [False, True]
    assert not state.hand_finished


def test_postflop_bet_uses_cumulative_raise_to():
    # On the flop with bets [300, 300], "bet 300" is raise-to 600.
    actions = [
        a(Players.P1, 'raise', 300), a(Players.P2, 'call'),
        a(Players.P2, 'raise', 600),
    ]
    state = replay_hand(FLOP3, actions)
    assert state.street == settings.FLOP
    assert state.bets == [300, 600]
    assert state.current_player == Players.P1
    assert state.last_full_raise_size == 300
    assert state.acted_since_last_full_raise == [False, True]


def test_postflop_raise_below_street_min_rejected():
    # New street resets lfrs to BB: bet-to 650 after [600, 600] on the turn is
    # size 50 < 100 -> illegal.
    actions = [
        a(Players.P1, 'raise', 300), a(Players.P2, 'call'),
        a(Players.P2, 'raise', 600), a(Players.P1, 'call'),
        a(Players.P2, 'raise', 650),
    ]
    expect_error('illegal_action', TURN4, actions)


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS {name}')
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f'FAIL {name}: {e}')
    sys.exit(1 if failed else 0)
