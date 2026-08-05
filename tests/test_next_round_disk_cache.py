"""Expensive NextRoundValue bucketing enumerations persist to disk.

The preflop->flop boundary enumerates 22100 flops (~1-2 min); the result only
depends on the global bucket centroids, so it is written to data/cache/ once
and loaded on every subsequent server start.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
import torch

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.nets import next_round_value
from deepstack.nets.next_round_value import NextRoundValue

FLOP_BOARD = torch.tensor([0, 4, 8], dtype=torch.long)


class DummyNn:
    bucket_count = settings.bucket_count

    def get_value(self, inputs, output):
        output.zero_()


@pytest.fixture()
def disk_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'cache_directory', str(tmp_path))
    # Persist everything in tests (real threshold only catches the huge
    # preflop enumeration).
    monkeypatch.setattr(next_round_value, '_PERSIST_MIN_BOARD_COUNT', 1)
    next_round_value._NEXT_ROUND_CACHE.clear()
    yield tmp_path
    next_round_value._NEXT_ROUND_CACHE.clear()


def snapshot(nrv):
    return (nrv.next_boards.clone(), nrv._bucket_idx.clone(),
            nrv._valid_mask.clone(), nrv._weight, nrv.board_count)


def test_enumeration_persists_and_reloads(disk_cache, monkeypatch):
    nrv1 = NextRoundValue(DummyNn(), FLOP_BOARD)
    first = snapshot(nrv1)
    files = list(disk_cache.rglob('*.pt'))
    assert files, 'expected a persisted cache file'

    # Cold in-memory cache; any recompute would call compute_buckets.
    next_round_value._NEXT_ROUND_CACHE.clear()

    def boom(board):
        raise AssertionError('recomputed instead of loading the disk cache')

    monkeypatch.setattr(bucketer, 'compute_buckets', boom)
    nrv2 = NextRoundValue(DummyNn(), FLOP_BOARD)
    second = snapshot(nrv2)

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
    assert torch.equal(first[2], second[2])
    assert first[3] == second[3] and first[4] == second[4]


def test_stale_centroids_fingerprint_forces_recompute(disk_cache, monkeypatch):
    NextRoundValue(DummyNn(), FLOP_BOARD)
    next_round_value._NEXT_ROUND_CACHE.clear()

    monkeypatch.setattr(next_round_value, '_centroids_fingerprint',
                        lambda street: 'different-centroids')
    calls = {'n': 0}
    real_compute = bucketer.compute_buckets

    def counting(board):
        calls['n'] += 1
        return real_compute(board)

    monkeypatch.setattr(bucketer, 'compute_buckets', counting)
    NextRoundValue(DummyNn(), FLOP_BOARD)
    assert calls['n'] > 0, 'stale fingerprint must trigger recompute'


def test_small_boards_not_persisted_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'cache_directory', str(tmp_path))
    next_round_value._NEXT_ROUND_CACHE.clear()
    NextRoundValue(DummyNn(), FLOP_BOARD)  # 49 boards < real threshold
    assert not list(tmp_path.rglob('*.pt'))
    next_round_value._NEXT_ROUND_CACHE.clear()


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
