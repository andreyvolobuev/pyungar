"""get_value_batch chunking: memory-bounded, numerically equivalent.

The preflop first-node solve batches N depth-limited nodes x 22100 flops
through the NN in one shot — tens of GB of transients (MPS OOM on a 64GB M4).
Chunking over nodes bounds the peak; postflop solves (49 next boards) must
always fit one chunk so the data-gen hot path is untouched.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings
from deepstack.nets import next_round_value
from deepstack.nets.next_round_value import NextRoundValue

FLOP_BOARD = torch.tensor([0, 4, 8], dtype=torch.long)
N_NODES = 7


class TinyNn:
    """Deterministic linear map with the ValueNn interface."""

    def __init__(self):
        gen = torch.Generator().manual_seed(99)
        bc = settings.bucket_count
        self._w = (torch.randn(2 * bc + 1, 2 * bc, generator=gen) * 0.01).to(
            device=settings.device, dtype=settings.dtype)

    @torch.no_grad()
    def get_value(self, inputs, output):
        output.copy_(inputs @ self._w)


def run_batches(max_rows, accumulate):
    torch.manual_seed(7)
    nrv = NextRoundValue(TinyNn(), FLOP_BOARD)
    ranges = torch.rand(N_NODES, 2, 1326, dtype=settings.dtype,
                        device=settings.device)
    pots = torch.linspace(200, 4000, N_NODES).to(dtype=settings.dtype,
                                                 device=settings.device)
    saved = settings.next_round_value_max_batch_rows
    settings.next_round_value_max_batch_rows = max_rows
    try:
        if accumulate:
            nrv.start_computation(skip_iters=1)
        out1 = nrv.get_value_batch(ranges, pots).clone()
        out2 = nrv.get_value_batch(ranges * 0.5, pots).clone()
    finally:
        settings.next_round_value_max_batch_rows = saved
    cfv_memory = None
    if accumulate and nrv._cfv_memory is not None:
        cfv_memory = nrv._cfv_memory.clone()
    return out1, out2, cfv_memory


def test_chunked_equals_unchunked():
    # 49 boards/node: budget of 60 rows forces ~1-node chunks.
    big1, big2, big_mem = run_batches(max_rows=10_000_000, accumulate=True)
    small1, small2, small_mem = run_batches(max_rows=60, accumulate=True)

    assert torch.allclose(big1, small1, rtol=1e-6, atol=1e-9)
    assert torch.allclose(big2, small2, rtol=1e-6, atol=1e-9)
    assert big_mem is not None and small_mem is not None
    assert torch.allclose(big_mem, small_mem, rtol=1e-6, atol=1e-9)


def test_no_accumulation_path_also_equal():
    big1, big2, _ = run_batches(max_rows=10_000_000, accumulate=False)
    small1, small2, _ = run_batches(max_rows=60, accumulate=False)
    assert torch.allclose(big1, small1, rtol=1e-6, atol=1e-9)
    assert torch.allclose(big2, small2, rtol=1e-6, atol=1e-9)


def test_default_budget_keeps_postflop_single_chunk():
    # 4081 nodes x 49 boards fit the default budget: the common postflop
    # solve must never pay chunking overhead.
    assert settings.next_round_value_max_batch_rows >= 4000 * 49


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
