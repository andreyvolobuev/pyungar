"""A packaged ensemble checkpoint must load through ValueNn transparently.

Measured basis (2026-08-16): averaging the four near-equal flop checkpoints
(v3, b3v13, b3v1, b4v11) cuts range-weighted card-space error 13% on BOTH
eval sets (fresh 0.1188 -> 0.1030, frozen 0.2220 -> 0.1922), where earlier
ensembles with a weak member always LOST to their best member. The package
is one .pt with 'ensemble_state_dicts'; every consumer keeps calling
get_value and must see exactly the member-mean.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.nets import net_builder


def _tiny_net(seed):
    torch.manual_seed(seed)
    return net_builder.build_net(bucket_count=7)


def test_ensemble_net_outputs_member_mean():
    members = [_tiny_net(1), _tiny_net(2), _tiny_net(3)]
    ens = net_builder.build_ensemble_net(
        bucket_count=7, state_dicts=[m.state_dict() for m in members])
    x = torch.randn(5, 2 * 7 + 1)
    with torch.no_grad():
        expected = torch.stack([m(x) for m in members]).mean(dim=0)
        got = ens(x)
    assert torch.allclose(got, expected, atol=1e-6)


def test_value_nn_loads_ensemble_checkpoint(tmp_path, monkeypatch):
    from deepstack.nets.value_nn import ValueNn

    members = [_tiny_net(4), _tiny_net(5)]
    path = tmp_path / 'turn_value_net.pt'
    torch.save({
        'ensemble_state_dicts': [m.state_dict() for m in members],
        'bucket_scheme': settings.bucket_scheme,
        'bucket_count': 7,
    }, path)

    monkeypatch.setattr(settings, 'model_directory', str(tmp_path))
    nn = ValueNn(settings.TURN, bucket_count=7, compile_net=False)

    x = torch.randn(3, 2 * 7 + 1)
    out = torch.zeros(3, 2 * 7)
    nn.get_value(x, out)
    with torch.no_grad():
        expected = torch.stack([m(x) for m in members]).mean(dim=0)
    assert torch.allclose(out, expected, atol=1e-6)


def test_value_nn_ensemble_rejects_wrong_scheme(tmp_path, monkeypatch):
    from deepstack.nets.value_nn import ValueNn

    path = tmp_path / 'turn_value_net.pt'
    torch.save({
        'ensemble_state_dicts': [_tiny_net(6).state_dict()],
        'bucket_scheme': 'perboard',
        'bucket_count': 7,
    }, path)
    monkeypatch.setattr(settings, 'model_directory', str(tmp_path))

    import pytest
    with pytest.raises(RuntimeError, match='bucket scheme'):
        ValueNn(settings.TURN, bucket_count=7, compile_net=False)
