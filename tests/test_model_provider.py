"""MockValueNn contract + ModelProvider single-load / shared first-node (M3)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings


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


def test_mock_value_nn_contract():
    from deepstack.services.bot.models import MockValueNn

    for bucket_count in (settings.bucket_count, settings.aux_bucket_count):
        nn = MockValueNn(settings.FLOP, bucket_count)
        inputs = torch.randn(3, 2 * bucket_count + 1,
                             dtype=settings.dtype, device=settings.device)
        out1 = torch.zeros(3, 2 * bucket_count,
                           dtype=settings.dtype, device=settings.device)
        out2 = torch.zeros_like(out1)
        nn.get_value(inputs, out1)
        nn.get_value(inputs, out2)
        assert torch.equal(out1, out2), 'mock NN must be deterministic'
        assert not torch.all(out1 == 0), 'mock NN must produce nonzero values'

        other = torch.zeros_like(out1)
        nn.get_value(inputs * 2.0, other)
        assert not torch.equal(out1, other)


@pytest.fixture(scope='module')
def mock_provider(fast_cfr):
    from deepstack.services.bot.models import ModelProvider
    return ModelProvider(mode='mock')


def test_mock_provider_describe(mock_provider):
    info = mock_provider.describe()
    assert info['mode'] == 'mock'
    assert set(info['models']) == {'flop', 'turn', 'preflop_aux'}


def test_resolvers_share_first_node_solve(mock_provider):
    r1 = mock_provider.new_resolver()
    r2 = mock_provider.new_resolver()
    assert r1.first_node_resolving is r2.first_node_resolving
    assert r1._preflop_cache is r2._preflop_cache
    assert torch.equal(r1.starting_cfvs_p1, r2.starting_cfvs_p1)


def _write_checkpoint(path, bucket_count):
    from deepstack.nets import net_builder
    net = net_builder.build_net(bucket_count)
    torch.save({'model_state_dict': net.state_dict(), 'epoch': 0}, path)


def test_real_mode_loads_dropped_in_checkpoints(tmp_path, monkeypatch):
    from deepstack.services.bot.models import ModelProvider

    _write_checkpoint(tmp_path / 'flop_value_net.pt', settings.bucket_count)
    _write_checkpoint(tmp_path / 'turn_value_net.pt', settings.bucket_count)
    _write_checkpoint(tmp_path / 'preflop_value_net.pt', settings.aux_bucket_count)
    monkeypatch.setattr(settings, 'model_directory', str(tmp_path))

    provider = ModelProvider(mode='real', compile_net=False)
    info = provider.describe()
    assert info['mode'] == 'real'
    resolver = provider.new_resolver()
    assert resolver.first_node_resolving is provider.shared_first_node[0]


def test_real_mode_missing_checkpoints_raise(tmp_path, monkeypatch):
    from deepstack.services.bot.models import ModelProvider

    monkeypatch.setattr(settings, 'model_directory', str(tmp_path))
    with pytest.raises(FileNotFoundError) as exc_info:
        ModelProvider(mode='real', compile_net=False)
    assert 'value_net' in str(exc_info.value)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
