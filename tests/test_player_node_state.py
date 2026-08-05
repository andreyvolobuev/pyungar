"""A short all-in does not reopen betting — the node must say so.

P1 bets to 1000 (a full 900 raise over the 100 big blind). P2 shoves to 1200,
which is only a 200 increment: not a full raise. P1 has already acted since
the last full raise, so P1 may only call or fold. With the Node() defaults
(min raise = BB, nobody has acted) the tree would offer P1 a re-raise.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.settings import Players
from deepstack.play.player import DeepStackPlayer
from deepstack.solver.bet_sizing import BetSizing


def test_short_all_in_does_not_reopen_betting():
    node = DeepStackPlayer._build_node(
        board=[],
        bets=[1000, 1200],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
        last_full_raise_size=900.0,
        acted_since_last_full_raise=[True, False],
    )

    assert BetSizing().get_possible_bets(node).numel() == 0


def test_defaults_match_previous_behaviour():
    node = DeepStackPlayer._build_node(
        board=[],
        bets=[50, 100],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=0,
    )

    assert node.last_full_raise_size == float(settings.big_blind)
    assert node.acted_since_last_full_raise == [False, False]


def test_matches_bot_service_node():
    """The two front ends must build the same root for the same state."""
    from deepstack.services.bot.engines import state_to_node
    from deepstack.services.bot.hand_replay import replay_hand

    state = replay_hand([], [
        {'actor': Players.P1, 'action': 'raise', 'amount': 1000},
        {'actor': Players.P2, 'action': 'raise', 'amount': 1900},
    ])
    service_node = state_to_node(state)

    player_node = DeepStackPlayer._build_node(
        board=[],
        bets=list(state.bets),
        street=state.street,
        current_player=state.current_player,
        num_actions_this_round=state.num_actions_this_round,
        last_full_raise_size=state.last_full_raise_size,
        acted_since_last_full_raise=list(state.acted_since_last_full_raise),
    )

    assert player_node.last_full_raise_size == service_node.last_full_raise_size
    assert (player_node.acted_since_last_full_raise
            == service_node.acted_since_last_full_raise)
    assert torch.allclose(player_node.bets, service_node.bets)
