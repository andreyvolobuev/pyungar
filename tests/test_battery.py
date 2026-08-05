"""Range-weighted action frequencies must be a probability distribution."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Actions
from deepstack.eval import battery


class _FakeResolving:
    """Two hands, two actions: fold with the first, call with the second."""

    def __init__(self):
        n = card_tools.HAND_COUNT
        strategy = torch.zeros(2, n, dtype=settings.dtype,
                               device=settings.device)
        strategy[0, 0] = 1.0
        strategy[1, 1] = 1.0
        self.resolve_results = {'strategy': strategy}

    def get_possible_actions(self):
        return [Actions.fold, Actions.ccall]


def test_frequencies_sum_to_one_over_the_range():
    player_range = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype,
                               device=settings.device)
    player_range[0] = 0.25
    player_range[1] = 0.75

    freq = battery.action_frequencies(_FakeResolving(), player_range)

    assert abs(freq['fold'] - 0.25) < 1e-6
    assert abs(freq['call'] - 0.75) < 1e-6
    assert abs(sum(freq.values()) - 1.0) < 1e-6


def test_every_anchor_names_a_real_spot():
    names = {spot['name'] for spot in battery.SPOTS}
    for anchor_name in battery.ANCHORS:
        assert anchor_name in names, f'anchor {anchor_name} has no spot'


def test_every_spot_is_walkable():
    """A step missing its public state would be silently resolved at the
    wrong node, so check the schema rather than trusting the literals."""
    state_keys = {'board', 'bets', 'street', 'num_actions'}
    for spot in battery.SPOTS:
        assert state_keys <= set(spot['decision']), spot['name']
        assert len(spot['hole']) == 4, spot['name']
        for step in spot['line']:
            assert state_keys <= set(step), spot['name']
            assert 'action' in step, spot['name']


# ---------------------------------------------------------------------------
# Raise legality. Without it every battery node gets Node()'s defaults, so the
# spot measured is not the spot declared.
# ---------------------------------------------------------------------------


def test_raise_state_of_the_opening_blinds():
    step = {'board': '', 'bets': [50, 100], 'street': settings.PREFLOP,
            'num_actions': 0}
    assert battery.raise_state(step) == (float(settings.big_blind),
                                         [False, False])


def test_raise_state_of_a_limp():
    """bb_vs_limp: bets are level, but the SB has acted."""
    step = {'board': '', 'bets': [100, 100], 'street': settings.PREFLOP,
            'num_actions': 1}
    assert battery.raise_state(step) == (float(settings.big_blind),
                                         [True, False])


def test_raise_state_of_a_half_pot_bet():
    """bb_flop_vs_half_pot: P1 bet 300 more, so the min re-raise is 300."""
    step = {'board': 'Kd8s3h', 'bets': [600, 300], 'street': settings.FLOP,
            'num_actions': 1}
    assert battery.raise_state(step) == (300.0, [True, False])


def test_raise_state_of_an_overbet():
    step = {'board': 'Kd8s3h', 'bets': [1800, 300], 'street': settings.FLOP,
            'num_actions': 1}
    assert battery.raise_state(step) == (1500.0, [True, False])


def test_raise_state_of_a_fresh_street():
    step = {'board': 'Kd8s3h2c', 'bets': [300, 300], 'street': settings.TURN,
            'num_actions': 0}
    assert battery.raise_state(step) == (float(settings.big_blind),
                                         [False, False])


def test_raise_state_can_be_declared_explicitly():
    """A short-all-in spot cannot be derived from bets alone; it must say so."""
    step = {'board': 'Kd8s3h', 'bets': [1000, 1200], 'street': settings.FLOP,
            'num_actions': 2, 'last_full_raise': 900.0, 'acted': (True, True)}
    assert battery.raise_state(step) == (900.0, [True, True])


def test_every_battery_node_gets_a_state_that_beats_the_defaults():
    """At least one battery node must differ from Node()'s defaults, or this
    whole mechanism is untested by the battery it exists for."""
    states = [battery.raise_state(step)
              for spot in battery.SPOTS
              for step in list(spot['line']) + [spot['decision']]]
    default = (float(settings.big_blind), [False, False])

    assert all(s[0] >= float(settings.big_blind) for s in states)
    assert any(s != default for s in states), \
        'no battery spot exercises raise legality'
