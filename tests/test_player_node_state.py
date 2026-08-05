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
    """A short all-in derived from replay_hand produces a node with no legal raises.

    P1 raises to 15000 (full raise of 14900). P2 goes all-in to 20000 (increment of 5000,
    which is less than 14900): a short all-in. P1 has already acted, so betting is not
    reopened. The node built from this state should offer P1 only call/fold, no raise.
    """
    from deepstack.services.bot.hand_replay import replay_hand

    def a(actor, action, amount):
        return {'actor': actor, 'action': action, 'amount': amount}

    state = replay_hand([], [
        a(Players.P1, 'raise', 15000),
        a(Players.P2, 'raise', 20000),
    ])

    node = DeepStackPlayer._build_node(
        board=state.board,
        bets=list(state.bets),
        street=state.street,
        current_player=state.current_player,
        num_actions_this_round=state.num_actions_this_round,
        last_full_raise_size=state.last_full_raise_size,
        acted_since_last_full_raise=list(state.acted_since_last_full_raise),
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
    """The two front ends must build the same node for a short all-in state.

    P1 raises to 15000 (full raise of 14900). P2 goes all-in to 20000 (short all-in).
    Both DeepStackPlayer._build_node and the bot service's state_to_node must produce
    identical nodes for this state, including correct raise-legality fields.
    """
    from deepstack.services.bot.engines import state_to_node
    from deepstack.services.bot.hand_replay import replay_hand

    def a(actor, action, amount):
        return {'actor': actor, 'action': action, 'amount': amount}

    state = replay_hand([], [
        a(Players.P1, 'raise', 15000),
        a(Players.P2, 'raise', 20000),
    ])
    service_node = state_to_node(state)

    player_node = DeepStackPlayer._build_node(
        board=state.board,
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
