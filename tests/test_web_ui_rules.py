"""Rules layer of the web UI: it must never disagree with the bot.

web_ui.rules is a thin, deliberately dumb wrapper over
bot_service.hand_replay.replay_hand — the same rule engine the bot uses to
interpret the history we send it. These tests pin the two things the wrapper
adds on top: recovering the visible board from an action list, and deriving
the set of legal actions from the replayed state.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack import settings
from deepstack.settings import Players
from deepstack.services.webui import rules

FULL_BOARD = [0, 4, 8, 12, 16]  # 2s 3s 4s 5s 6s


def a(actor, action, amount=None):
    item = {'actor': actor, 'action': action}
    if amount is not None:
        item['amount'] = amount
    return item


# ---------------------------------------------------------------------------
# replay(): street and visible board recovered from actions alone
# ---------------------------------------------------------------------------

def test_preflop_start_shows_no_board():
    state = rules.replay(FULL_BOARD, [])
    assert state.street == settings.PREFLOP
    assert state.current_player == Players.P1
    assert state.bets == [settings.small_blind, settings.big_blind]
    assert rules.visible_board(FULL_BOARD, state) == []


def test_limp_then_bb_option_stays_preflop():
    # SB limps: the round is NOT over, BB still has the option.
    state = rules.replay(FULL_BOARD, [a(Players.P1, 'call')])
    assert state.street == settings.PREFLOP
    assert state.current_player == Players.P2
    assert rules.visible_board(FULL_BOARD, state) == []


def test_limp_check_advances_to_flop():
    state = rules.replay(FULL_BOARD, [a(Players.P1, 'call'), a(Players.P2, 'check')])
    assert state.street == settings.FLOP
    assert state.current_player == Players.P2  # BB acts first postflop
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD[:3]


def test_board_grows_street_by_street():
    actions = [a(Players.P1, 'call'), a(Players.P2, 'check')]           # -> flop
    actions += [a(Players.P2, 'check'), a(Players.P1, 'check')]         # -> turn
    state = rules.replay(FULL_BOARD, actions)
    assert state.street == settings.TURN
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD[:4]

    actions += [a(Players.P2, 'check'), a(Players.P1, 'check')]         # -> river
    state = rules.replay(FULL_BOARD, actions)
    assert state.street == settings.RIVER
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD[:5]


def test_river_check_check_finishes_hand():
    actions = [a(Players.P1, 'call'), a(Players.P2, 'check')]
    for _ in range(3):
        actions += [a(Players.P2, 'check'), a(Players.P1, 'check')]
    state = rules.replay(FULL_BOARD, actions)
    assert state.hand_finished
    assert not state.all_in
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD


def test_fold_finishes_hand_and_keeps_board():
    state = rules.replay(FULL_BOARD, [a(Players.P1, 'fold')])
    assert state.hand_finished
    assert rules.visible_board(FULL_BOARD, state) == []


def test_all_in_shows_full_runout_regardless_of_street():
    # Preflop all-in and call: the hand is over, all five cards run out.
    actions = [a(Players.P1, 'raise', settings.stack), a(Players.P2, 'call')]
    state = rules.replay(FULL_BOARD, actions)
    assert state.hand_finished and state.all_in
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD


def test_all_in_on_flop_also_runs_out_fully():
    actions = [a(Players.P1, 'call'), a(Players.P2, 'check')]
    actions += [a(Players.P2, 'raise', settings.stack), a(Players.P1, 'call')]
    state = rules.replay(FULL_BOARD, actions)
    assert state.hand_finished and state.all_in
    assert rules.visible_board(FULL_BOARD, state) == FULL_BOARD


def test_replay_rejects_illegal_action():
    with pytest.raises(rules.ReplayError):
        rules.replay(FULL_BOARD, [a(Players.P2, 'call')])  # wrong actor


# ---------------------------------------------------------------------------
# legal_actions()
# ---------------------------------------------------------------------------

def test_sb_preflop_faces_the_blind():
    legal = rules.legal_actions(rules.replay(FULL_BOARD, []))
    assert legal['to_call'] == settings.big_blind - settings.small_blind
    assert legal['can_fold'] is True
    assert legal['can_check'] is False
    assert legal['can_call'] is True
    assert legal['can_raise'] is True
    # Min raise-to is BB + BB: the blind counts as the last full raise.
    assert legal['min_raise_to'] == 2 * settings.big_blind
    assert legal['max_raise_to'] == settings.stack


def test_bb_with_option_can_check_not_fold():
    legal = rules.legal_actions(rules.replay(FULL_BOARD, [a(Players.P1, 'call')]))
    assert legal['to_call'] == 0
    assert legal['can_check'] is True
    assert legal['can_fold'] is False  # nothing to fold against
    assert legal['min_raise_to'] == 2 * settings.big_blind


def test_min_raise_tracks_last_full_raise_size():
    # SB raises to 300 (size 200), BB must raise to at least 300 + 200 = 500.
    legal = rules.legal_actions(
        rules.replay(FULL_BOARD, [a(Players.P1, 'raise', 300)]))
    assert legal['to_call'] == 200
    assert legal['min_raise_to'] == 500


def test_min_raise_to_is_capped_at_the_stack():
    # Facing a near-all-in, the only legal raise is all-in itself.
    near = settings.stack - 10
    legal = rules.legal_actions(
        rules.replay(FULL_BOARD, [a(Players.P1, 'raise', near)]))
    assert legal['can_raise'] is True
    assert legal['min_raise_to'] == settings.stack
    assert legal['max_raise_to'] == settings.stack


def test_cannot_raise_over_an_all_in():
    legal = rules.legal_actions(
        rules.replay(FULL_BOARD, [a(Players.P1, 'raise', settings.stack)]))
    assert legal['can_raise'] is False
    assert legal['can_call'] is True
    assert legal['to_call'] == settings.stack - settings.big_blind


def test_full_reraise_keeps_betting_open():
    # 300 (size 200), then 500 (size 200) — both full raises, so P1 may raise
    # again, to at least 500 + 200.
    actions = [a(Players.P1, 'raise', 300), a(Players.P2, 'raise', 500)]
    legal = rules.legal_actions(rules.replay(FULL_BOARD, actions))
    assert legal['can_raise'] is True
    assert legal['min_raise_to'] == 700


def test_legal_actions_raises_when_hand_is_over():
    state = rules.replay(FULL_BOARD, [a(Players.P1, 'fold')])
    with pytest.raises(ValueError):
        rules.legal_actions(state)


# ---------------------------------------------------------------------------
# Every raise-to legal_actions() advertises must survive replay_hand()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('actions', [
    [],
    [a(Players.P1, 'call')],
    [a(Players.P1, 'raise', 300)],
    [a(Players.P1, 'raise', 300), a(Players.P2, 'raise', 900)],
    [a(Players.P1, 'call'), a(Players.P2, 'check')],
])
def test_advertised_raise_bounds_are_accepted_by_the_bot_rule_engine(actions):
    from deepstack.services.bot.hand_replay import replay_hand

    state = rules.replay(FULL_BOARD, actions)
    legal = rules.legal_actions(state)
    if not legal['can_raise']:
        return
    board = rules.visible_board(FULL_BOARD, state)
    for amount in (legal['min_raise_to'], legal['max_raise_to']):
        extended = actions + [a(state.current_player, 'raise', amount)]
        # Accepted by our wrapper *and* by the bot against the exact board we
        # would have sent it — this is the desync guard.
        rules.replay(FULL_BOARD, extended)
        replay_hand(board, extended)
