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
