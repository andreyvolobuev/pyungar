"""DeepStackEngine drives ContinualResolving with exact replayed state (M3).

Uses mock NNs and tiny CFR iteration counts: the values are poker-garbage but
exercise exactly the code path real checkpoints will use.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings
from deepstack.settings import Players
from deepstack.services.bot.hand_replay import replay_hand

BOARD_BY_STREET = {
    settings.PREFLOP: [],
    settings.FLOP: [0, 4, 8],
    settings.TURN: [0, 4, 8, 12],
    settings.RIVER: [0, 4, 8, 12, 16],
}


@pytest.fixture(autouse=True, scope='module')
def fast_cfr(tmp_path_factory):
    saved_iters = dict(settings.cfr_iters)
    saved_skips = dict(settings.cfr_skip_iters)
    saved_cache = settings.cache_directory
    settings.apply_cfr_iter_overrides(4)
    # Isolate the startup caches: tests must not touch (or prune!) data/cache/.
    settings.cache_directory = str(tmp_path_factory.mktemp('cache'))
    yield
    settings.cfr_iters.update(saved_iters)
    settings.cfr_skip_iters.update(saved_skips)
    settings.cache_directory = saved_cache


@pytest.fixture(scope='module')
def provider(fast_cfr):
    from deepstack.services.bot.models import ModelProvider
    return ModelProvider(mode='mock')


class RecordingResolver:
    """Wraps ContinualResolving, recording every Node passed to compute_action."""

    def __init__(self, inner):
        self.inner = inner
        self.nodes = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def compute_action(self, node):
        self.nodes.append(node)
        return self.inner.compute_action(node)


def street_for(history):
    for street, board in BOARD_BY_STREET.items():
        try:
            replay_hand(board, history)
            return street
        except Exception:
            continue
    raise AssertionError(f'no consistent street for {history}')


def drive_hand(engine, position):
    """Play one hand to completion; opponent passively calls/checks.

    Returns the list of (ReplayedState, action) pairs at the bot's decisions.
    """
    torch.manual_seed(0)
    engine.start_new_hand(position, [48, 46])
    opp = 3 - position

    history = []
    if position == Players.P2:
        history.append({'actor': Players.P1, 'action': 'raise', 'amount': 300})

    decisions = []
    for _ in range(50):
        state = replay_hand(BOARD_BY_STREET[street_for(history)], history)
        if state.hand_finished:
            break
        if state.current_player == position:
            action = engine.act(state)
            assert action['action'] in ('fold', 'call', 'raise')
            item = {'actor': position, 'action': action['action']}
            if action['action'] == 'raise':
                item['amount'] = action['amount']
            elif action['action'] == 'call' and \
                    state.bets[position - 1] == state.bets[opp - 1]:
                item['action'] = 'check'
            decisions.append((state, action))
        else:
            facing = state.bets[opp - 1] < state.bets[position - 1]
            item = {'actor': opp, 'action': 'call' if facing else 'check'}
        history.append(item)
        # Validates legality of everything, including the bot's raise amounts.
        replay_hand(BOARD_BY_STREET[street_for(history)], history)
    else:
        raise AssertionError('hand did not finish')
    return decisions


def test_engine_plays_full_hand_as_sb(provider):
    from deepstack.services.bot.engines import DeepStackEngine
    engine = DeepStackEngine(provider)
    assert engine.name == 'deepstack'
    decisions = drive_hand(engine, Players.P1)
    assert decisions, 'bot never acted'


def test_engine_plays_full_hand_as_bb_and_node_carries_raise_state(provider):
    from deepstack.services.bot.engines import DeepStackEngine
    engine = DeepStackEngine(provider)
    engine.resolver = RecordingResolver(engine.resolver)

    decisions = drive_hand(engine, Players.P2)
    assert decisions

    # First BB decision faces the scripted open-raise to 300.
    node0 = engine.resolver.nodes[0]
    assert float(node0.last_full_raise_size) == 200.0
    assert list(node0.acted_since_last_full_raise) == [True, False]
    assert int(node0.num_actions_this_round) == 1
    assert [int(b) for b in node0.bets.tolist()] == [300, 100]

    # Every recorded node mirrors the replayed state it came from.
    for (state, _), node in zip(decisions, engine.resolver.nodes):
        assert int(node.street) == state.street
        assert int(node.current_player) == state.current_player
        assert float(node.last_full_raise_size) == float(state.last_full_raise_size)
        assert list(node.acted_since_last_full_raise) == \
            list(state.acted_since_last_full_raise)
        assert int(node.num_actions_this_round) == state.num_actions_this_round


def test_engine_rejects_wrong_turn(provider):
    from deepstack.services.bot.engines import DeepStackEngine
    engine = DeepStackEngine(provider)
    engine.start_new_hand(Players.P1, [48, 46])
    state = replay_hand([], [{'actor': Players.P1, 'action': 'raise', 'amount': 300}])
    with pytest.raises(AssertionError):
        engine.act(state)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
