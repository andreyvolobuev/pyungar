"""Solved preflop first node persists to disk; a cache hit is numerically
identical to a live solve and skips minutes of startup CFR (M-cache).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.solver.resolving import Resolving

FLOP_BOARDS = [torch.tensor([0, 4, 8], dtype=torch.long),
               torch.tensor([3, 21, 47], dtype=torch.long)]


@pytest.fixture(autouse=True, scope='module')
def fast_cfr():
    saved_iters = dict(settings.cfr_iters)
    saved_skips = dict(settings.cfr_skip_iters)
    settings.apply_cfr_iter_overrides(4)
    yield
    settings.cfr_iters.update(saved_iters)
    settings.cfr_skip_iters.update(saved_skips)


@pytest.fixture(scope='module')
def cache_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp('cache')
    saved = settings.cache_directory
    settings.cache_directory = str(path)
    yield path
    settings.cache_directory = saved


@pytest.fixture(scope='module')
def providers(cache_dir):
    """provider1 solves live and writes the cache; provider2 must load it."""
    from deepstack.services.bot.models import ModelProvider

    solves = {'n': 0}
    original = Resolving.resolve_first_node

    def counting(self, *args, **kwargs):
        solves['n'] += 1
        return original(self, *args, **kwargs)

    Resolving.resolve_first_node = counting
    try:
        p1 = ModelProvider(mode='mock')
        solves_after_first = solves['n']
        p2 = ModelProvider(mode='mock')
    finally:
        Resolving.resolve_first_node = original
    return p1, p2, solves_after_first, solves['n']


def test_first_provider_solves_and_writes_cache(providers, cache_dir):
    _, _, first_solves, _ = providers
    assert first_solves == 1
    assert list(cache_dir.rglob('first_node*.pt')), 'no first-node cache written'


def test_second_provider_loads_without_solving(providers):
    _, _, first_solves, total_solves = providers
    assert total_solves == first_solves, 'cache hit must not re-solve'


def test_cached_first_node_is_numerically_identical(providers):
    p1, p2, _, _ = providers
    live = p1.shared_first_node[0]
    cached = p2.shared_first_node[0]

    assert cached.get_possible_actions() == list(live.get_possible_actions())
    assert torch.equal(p1.shared_first_node[1], p2.shared_first_node[1])
    assert torch.equal(cached.get_opponent_range(), live.get_opponent_range())

    from deepstack.settings import Actions
    for action in cached.get_possible_actions():
        assert torch.equal(cached.get_action_strategy(action),
                           live.get_action_strategy(action))
        assert torch.equal(cached.get_action_cfv(action),
                           live.get_action_cfv(action))
        if action == Actions.fold:
            continue
        for board in FLOP_BOARDS:
            live_cfv = live.get_chance_action_cfv(action, board)
            cached_cfv = cached.get_chance_action_cfv(action, board)
            assert torch.allclose(live_cfv, cached_cfv, atol=0, rtol=0), \
                f'chance CFV mismatch for action {action} board {board.tolist()}'


def test_stale_key_forces_resolve(providers, cache_dir):
    from deepstack.services.bot.models import ModelProvider

    solves = {'n': 0}
    original = Resolving.resolve_first_node

    def counting(self, *args, **kwargs):
        solves['n'] += 1
        return original(self, *args, **kwargs)

    saved_iters = dict(settings.cfr_iters)
    saved_skips = dict(settings.cfr_skip_iters)
    settings.apply_cfr_iter_overrides('preflop=5')
    Resolving.resolve_first_node = counting
    try:
        ModelProvider(mode='mock')
    finally:
        Resolving.resolve_first_node = original
        settings.cfr_iters.update(saved_iters)
        settings.cfr_skip_iters.update(saved_skips)
    assert solves['n'] == 1, 'changed CFR iters must invalidate the cache'
    # Saving under the new key prunes stale entries (old model versions
    # would otherwise pile up 250MB each).
    files = list(cache_dir.rglob('first_node*.pt'))
    assert len(files) == 1, f'stale cache files not pruned: {files}'


def test_engine_plays_through_flop_with_cached_first_node(providers):
    """Exercises get_chance_action_cfv on the cached node via a real street
    transition (bot=SB limps, BB checks, flop decision)."""
    from deepstack.settings import Players
    from deepstack.services.bot.engines import DeepStackEngine
    from deepstack.services.bot.hand_replay import replay_hand

    _, p2, _, _ = providers
    engine = DeepStackEngine(p2)
    torch.manual_seed(0)
    engine.start_new_hand(Players.P1, [48, 46])

    state = replay_hand([], [])
    first = engine.act(state)
    assert first['action'] in ('fold', 'call', 'raise')
    if first['action'] == 'fold':
        pytest.skip('bot folded preflop; transition not reachable this seed')

    actions = [{'actor': Players.P1, 'action': first['action']}]
    if first['action'] == 'raise':
        actions[0]['amount'] = first['amount']
        actions.append({'actor': Players.P2, 'action': 'call'})
    else:
        actions[0]['action'] = 'call'
        actions.append({'actor': Players.P2, 'action': 'check'})
    actions.append({'actor': Players.P2, 'action': 'check'})

    flop_state = replay_hand([0, 4, 8], actions)
    result = engine.act(flop_state)
    assert result['action'] in ('fold', 'call', 'raise')


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
