"""Carry no-limit raise legality state through to the lookahead root.

The DeepStackPlayer._build_node method now accepts last_full_raise_size and
acted_since_last_full_raise, which gate legal raises via two independent filters:
(1) raises below last_full_raise_size are illegal unless all-in, and
(2) if a player has acted since the last full raise, they cannot re-raise.

Table S3's current fractions are all >= 0.5, so filter (1) never fires today.
These fields become load-bearing when smaller fractions are introduced.
Filter (2) discriminates only when opp_bet < stack; the tests verify both paths.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.settings import Players
from deepstack.play.player import DeepStackPlayer
from deepstack.solver.bet_sizing import BetSizing


def test_last_full_raise_size_filters_sub_minimum_bets():
    """last_full_raise_size filters sub-minimum raises when fraction < 0.5.

    With BetSizing([0.25, 0.5, 1.0]), the quarter-pot bet of 450 is legal only
    if it meets the minimum raise. With last_full_raise_size=200, a 350-chip
    raise is sub-minimum and filtered out. With defaults (lfr=big_blind=100),
    the 350-chip raise is legal and 450 appears.

    This guards against future work that lowers the bet fractions; currently,
    Table S3's fractions are all >= 0.5, so this filter never fires. But the
    field is now load-bearing as soon as smaller fractions appear.
    """
    # Node WITH last_full_raise_size=200: quarter-pot (450) is filtered out
    node_with_lfr = DeepStackPlayer._build_node(
        board=[],
        bets=[100, 300],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
        last_full_raise_size=200.0,
        acted_since_last_full_raise=[False, False],
    )
    bets_with_lfr = BetSizing([0.25, 0.5, 1.0]).get_possible_bets(node_with_lfr)
    bets_with_lfr_list = sorted(bets_with_lfr.tolist())

    # Node WITHOUT last_full_raise_size (defaults to big_blind=100): includes 450
    node_default = DeepStackPlayer._build_node(
        board=[],
        bets=[100, 300],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
    )
    bets_default = BetSizing([0.25, 0.5, 1.0]).get_possible_bets(node_default)
    bets_default_list = sorted(bets_default.tolist())

    # Assert the difference
    assert bets_with_lfr_list != bets_default_list, \
        f"last_full_raise_size should filter bets but didn't: {bets_with_lfr_list} vs {bets_default_list}"
    # Specifically, default should include 450 and lfr=200 should not
    assert 450.0 in [b[0] for b in bets_default_list], \
        f"Default lfr should allow 450, got {bets_default_list}"
    assert 450.0 not in [b[0] for b in bets_with_lfr_list], \
        f"lfr=200 should filter 450, got {bets_with_lfr_list}"


def test_short_all_in_does_not_reopen_betting():
    """acted_since_last_full_raise prevents re-raising when opp_bet < stack.

    P1 raises to 1000, P2 raises to 1200 (a 200-chip increment, sub-minimum).
    At P1's decision point, acted_since_last_full_raise=[True, True] (both players
    have acted since the last full raise of 900). P1 cannot re-raise because betting
    was not reopened.

    This state (bets=[1000, 1200], acted=[True, True]) is reachable through
    game_manager.apply_action (terminal front end), which accepts a raise amount
    without enforcing a minimum-raise check — enabling the short non-all-in raise.
    It is NOT reachable through hand_replay, which requires sub-minimum raises
    to be all-in.
    """
    # Node WITH acted=[True, True]: should have no raises
    node_acted = DeepStackPlayer._build_node(
        board=[],
        bets=[1000, 1200],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
        last_full_raise_size=900.0,
        acted_since_last_full_raise=[True, True],
    )
    bets_acted = BetSizing().get_possible_bets(node_acted)

    # Node WITHOUT acted (defaults to [False, False]): should have raises
    node_default = DeepStackPlayer._build_node(
        board=[],
        bets=[1000, 1200],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
        last_full_raise_size=900.0,
    )
    bets_default = BetSizing().get_possible_bets(node_default)

    # Assert the acted gate discriminates
    assert bets_acted.numel() == 0, \
        f"acted=[True, True] should block raises, got {sorted(bets_acted.tolist())}"
    assert bets_default.numel() > 0, \
        f"defaults should allow raises, got {bets_default.numel()}"


def test_defaults_match_previous_behaviour():
    """Backward compatibility: omitting raise-legality fields uses Node() defaults."""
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
    """The two front ends build the same node for a short all-in state.

    P1 raises to 15000 (full raise of 14900). P2 goes all-in to 20000 (short all-in
    with increment of 5000 < 14900). Both DeepStackPlayer._build_node and the bot
    service's state_to_node must produce identical nodes, including correct
    raise-legality fields (last_full_raise_size=14900, acted=[True, True]).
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
