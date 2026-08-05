"""The ACPC front end must carry raise-legality state, like the others.

DeepStackPlayer.act takes last_full_raise_size / acted_since_last_full_raise,
and game_manager and the bot service both track and pass them. acpc_client
passed neither, so after an opponent's short all-in the bot could offer a
re-raise the dealer rejects. These tests pin the reconstruction against the
same rules game_manager.GameState applies.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.settings import Players
from deepstack.play.acpc_client import compute_game_state, parse_matchstate
from deepstack.play.player import DeepStackPlayer
from deepstack.solver.bet_sizing import BetSizing


def _state(actions, cards='Ah Kd|', position=0, hand=1):
    """compute_game_state for a MATCHSTATE with the given betting string."""
    cards = cards.replace(' ', '')
    return compute_game_state(
        parse_matchstate(f'MATCHSTATE:{position}:{hand}:{actions}:{cards}'))


def test_blinds_only_is_the_opening_state():
    state = _state('')

    assert state['bets'] == [settings.small_blind, settings.big_blind]
    assert state['last_full_raise_size'] == float(settings.big_blind)
    assert state['acted_since_last_full_raise'] == [False, False]


def test_a_limp_marks_only_the_limper_as_acted():
    state = _state('c')

    assert state['bets'] == [100, 100]
    assert state['last_full_raise_size'] == float(settings.big_blind)
    assert state['acted_since_last_full_raise'] == [True, False]


def test_a_full_raise_sets_its_size_and_reopens_betting():
    """SB raises TO 300 over the BB's 100: a 200-chip raise."""
    state = _state('r300')

    assert state['bets'] == [300, 100]
    assert state['last_full_raise_size'] == 200.0
    # The raise reopened betting; only the raiser has acted since.
    assert state['acted_since_last_full_raise'] == [True, False]


def test_a_short_raise_does_not_reopen_betting():
    """The defect this closes, in the spot where it is observable.

    Same scenario tests/test_player_node_state.py uses: P1 raises to 1000 (a
    900 full raise), P2 re-raises to only 1200 (a 200 increment). Betting is
    not reopened, and P1 — which has acted since the last full raise — may
    only call or fold. The acted gate discriminates only while opp_bet <
    stack, which is why this uses a short raise rather than an all-in (at
    opp_bet == stack there is no raise room left for either node, so the
    comparison below would be vacuously equal).
    """
    state = _state('r1000r1200')

    assert state['bets'] == [1000, 1200]
    assert state['last_full_raise_size'] == 900.0
    assert state['acted_since_last_full_raise'] == [True, True]
    assert state['current_player'] == Players.P1

    node = DeepStackPlayer._build_node(
        board=[], bets=state['bets'], street=state['street'],
        current_player=Players.P1,
        num_actions_this_round=state['num_actions_this_round'],
        last_full_raise_size=state['last_full_raise_size'],
        acted_since_last_full_raise=state['acted_since_last_full_raise'])
    assert BetSizing().get_possible_bets(node).numel() == 0, \
        'betting was reopened by a short raise'

    # Without the state — what the ACPC client used to build — the same spot
    # offers re-raises the dealer would reject.
    naive = DeepStackPlayer._build_node(
        board=[], bets=state['bets'], street=state['street'],
        current_player=Players.P1,
        num_actions_this_round=state['num_actions_this_round'])
    assert BetSizing().get_possible_bets(naive).numel() > 0


def test_state_resets_on_a_new_street():
    """Postflop opens fresh: BB acts first, min raise is one big blind."""
    state = _state('r300c/', cards='AhKd|/2s3h7h')

    assert state['street'] == settings.FLOP
    assert state['bets'] == [300, 300]
    assert state['last_full_raise_size'] == float(settings.big_blind)
    assert state['acted_since_last_full_raise'] == [False, False]
    assert state['current_player'] == Players.P2


def test_postflop_bet_is_measured_against_the_street_entry_level():
    """A flop bet of 300 into a 300-committed pot is a 300 raise, not 600."""
    state = _state('r300c/r600', cards='AhKd|/2s3h7h')

    assert state['bets'] == [300, 600]
    assert state['last_full_raise_size'] == 300.0
    assert state['acted_since_last_full_raise'] == [False, True]
    assert state['current_player'] == Players.P1
