"""Guard against resuming continual re-solving from mid-hand (session loss).

ContinualResolving keeps per-hand range/CFV state that only exists in memory.
If a session is lost mid-hand (process restart, TTL eviction, manual delete)
and a request arrives for a non-start node, the solver must NOT silently
return a preflop-root strategy for e.g. a turn node — it must fail loud.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings
from deepstack.settings import Players
from deepstack.solver.tree_builder import Node
from deepstack.solver.continual_resolving import (
    ContinualResolving, MidHandResumeError, is_hand_start_node)


def make_node(street, current_player, num_actions, bets):
    node = Node()
    node.board = torch.tensor([], dtype=torch.long)
    node.street = street
    node.current_player = current_player
    node.bets = torch.tensor(bets, dtype=settings.dtype)
    node.terminal = False
    node.num_actions_this_round = num_actions
    node.last_full_raise_size = float(settings.big_blind)
    node.acted_since_last_full_raise = [False, False]
    return node


# --- pure predicate ---

def test_p1_preflop_root_is_hand_start():
    node = make_node(settings.PREFLOP, Players.P1, 0, [50, 100])
    assert is_hand_start_node(Players.P1, node) is True


def test_p2_first_reply_is_hand_start():
    # P1 acted once (limp or open-raise); P2 now faces its first decision.
    node = make_node(settings.PREFLOP, Players.P2, 1, [300, 100])
    assert is_hand_start_node(Players.P2, node) is True


def test_p1_turn_node_is_not_hand_start():
    node = make_node(settings.TURN, Players.P1, 0, [600, 600])
    assert is_hand_start_node(Players.P1, node) is False


def test_p2_flop_node_is_not_hand_start():
    node = make_node(settings.FLOP, Players.P2, 0, [300, 300])
    assert is_hand_start_node(Players.P2, node) is False


def test_p1_preflop_after_reraise_is_not_hand_start():
    # decision_id would be >0 for a legit P1 3-bet reply; seeing it at
    # decision_id 0 means the session was lost on the preflop.
    node = make_node(settings.PREFLOP, Players.P1, 2, [300, 900])
    assert is_hand_start_node(Players.P1, node) is False


def test_p2_preflop_root_num_actions_zero_is_not_hand_start():
    # P2 can never be first to act with zero prior actions on the preflop.
    node = make_node(settings.PREFLOP, Players.P2, 0, [50, 100])
    assert is_hand_start_node(Players.P2, node) is False


# --- guard fires inside _resolve_node without touching the first-node solve ---

def _bare_resolver(position):
    resolver = ContinualResolving.__new__(ContinualResolving)
    resolver.position = position
    resolver.decision_id = 0
    return resolver


def test_resolve_node_raises_on_midhand_turn_p1():
    resolver = _bare_resolver(Players.P1)
    node = make_node(settings.TURN, Players.P1, 0, [600, 600])
    with pytest.raises(MidHandResumeError):
        resolver._resolve_node(node)


def test_resolve_node_raises_on_midhand_flop_p2():
    resolver = _bare_resolver(Players.P2)
    node = make_node(settings.FLOP, Players.P2, 0, [300, 300])
    with pytest.raises(MidHandResumeError):
        resolver._resolve_node(node)


def test_resolve_node_does_not_raise_for_valid_start_p1():
    # A legit start node must get past the guard (it then reads
    # first_node_resolving, absent on a bare instance -> AttributeError,
    # which proves the guard did NOT fire).
    resolver = _bare_resolver(Players.P1)
    resolver.starting_player_range = None
    node = make_node(settings.PREFLOP, Players.P1, 0, [50, 100])
    with pytest.raises(Exception) as exc_info:
        resolver._resolve_node(node)
    assert not isinstance(exc_info.value, MidHandResumeError)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
