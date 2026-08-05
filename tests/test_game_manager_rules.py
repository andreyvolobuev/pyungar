"""GameState betting rules match the solver's tree (M1b).

Bug being fixed: SB limp used to close preflop immediately, denying BB the
option — contradicts tree_builder (a limp creates a P2 decision node) and real
heads-up NLHE. Also deal_next_street must reset the min-raise state like
tree_builder does at chance nodes.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack import settings
from deepstack.settings import Players
from deepstack.play.game_manager import GameState


def test_sb_limp_leaves_bb_the_option():
    gs = GameState()
    gs.apply_action({'action': 'call'})
    assert not gs.finished
    assert gs.street == settings.PREFLOP
    assert gs.current_player == Players.P2
    assert gs.bets == {Players.P1: 100, Players.P2: 100}


def test_limp_then_bb_check_deals_flop():
    gs = GameState()
    gs.apply_action({'action': 'call'})
    gs.apply_action({'action': 'call'})  # BB checks (bets already equal)
    assert gs.street == settings.FLOP
    assert len(gs.board) == 3
    assert gs.current_player == Players.P2


def test_limp_then_bb_raise_continues_preflop():
    gs = GameState()
    gs.apply_action({'action': 'call'})
    gs.apply_action({'action': 'raise', 'raise_amount': 300})
    assert gs.street == settings.PREFLOP
    assert gs.current_player == Players.P1
    assert gs.bets == {Players.P1: 100, Players.P2: 300}


def test_new_street_resets_min_raise_state():
    gs = GameState()
    gs.apply_action({'action': 'raise', 'raise_amount': 900})
    gs.apply_action({'action': 'call'})
    assert gs.street == settings.FLOP
    assert gs.last_full_raise_size == settings.big_blind
    assert gs.acted_since_last_full_raise == {Players.P1: False, Players.P2: False}


def test_raise_call_flow_unchanged():
    gs = GameState()
    gs.apply_action({'action': 'raise', 'raise_amount': 300})
    assert gs.current_player == Players.P2
    gs.apply_action({'action': 'raise', 'raise_amount': 900})
    assert gs.current_player == Players.P1
    gs.apply_action({'action': 'call'})
    assert gs.street == settings.FLOP
    assert gs.bets == {Players.P1: 900, Players.P2: 900}


def test_fold_flow_unchanged():
    gs = GameState()
    gs.apply_action({'action': 'raise', 'raise_amount': 300})
    gs.apply_action({'action': 'fold'})
    assert gs.finished
    assert gs.folded_player == Players.P2


def test_replay_agrees_with_game_state():
    """Drive GameState and replay_hand with one script; states must agree."""
    from deepstack.services.bot.hand_replay import replay_hand

    script = [
        (Players.P1, {'action': 'raise', 'raise_amount': 300}),
        (Players.P2, {'action': 'call'}),
        (Players.P2, {'action': 'call'}),                          # check
        (Players.P1, {'action': 'raise', 'raise_amount': 600}),
        (Players.P2, {'action': 'call'}),
        (Players.P2, {'action': 'raise', 'raise_amount': 1400}),
    ]

    gs = GameState()
    replay_actions = []
    for actor, action in script:
        assert gs.current_player == actor
        equal_before = gs.bets[Players.P1] == gs.bets[Players.P2]
        gs.apply_action(action)
        if action['action'] == 'raise':
            replay_actions.append({'actor': actor, 'action': 'raise',
                                   'amount': action['raise_amount']})
        else:
            replay_actions.append({'actor': actor,
                                   'action': 'check' if equal_before else 'call'})

    state = replay_hand(gs.board, replay_actions)
    assert state.street == gs.street
    assert state.bets == [gs.bets[Players.P1], gs.bets[Players.P2]]
    assert state.current_player == gs.current_player
    assert state.last_full_raise_size == gs.last_full_raise_size
    assert state.acted_since_last_full_raise == [
        gs.acted_since_last_full_raise[Players.P1],
        gs.acted_since_last_full_raise[Players.P2]]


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
