"""Disk caches for per-board solve setup must be bit-identical to compute.

Covers the two artifacts that dominate flop-generation chunk setup:
  1. terminal_equity flop rollup (int16 sums + divisor -> equity matrix)
  2. next_round_value boundary bucketing (flop->turn, 49 next boards)

Both are persisted to data/cache/ on first compute; a reload must reproduce
the computed tensors exactly (torch.equal), since generated training samples
must not depend on cache state.

  DEEPSTACK_DEVICE=cpu venv/bin/python test_boundary_caches.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack import settings
from deepstack.cards import card_tools as ct


def test_rollup_cache():
    from deepstack.solver import terminal_equity as te

    board = ct.canonicalize_board(torch.tensor([0, 4, 8], dtype=torch.long))
    key = ct.board_to_key(board)
    path = te._rollup_cache_path(key)
    if os.path.exists(path):
        os.remove(path)

    eq = te.TerminalEquity()
    eq.set_board(board)                      # cold: compute + persist
    cold_equity = eq.equity_matrix.clone()
    cold_fold = eq.fold_matrix.clone()
    assert os.path.exists(path), 'rollup cache file not written'

    te._TERMINAL_EQUITY_CACHE.clear()        # force the disk path
    eq2 = te.TerminalEquity()
    eq2.set_board(board)                     # warm: load sums from disk
    assert torch.equal(cold_equity, eq2.equity_matrix), \
        'equity matrix differs after disk-cache reload'
    assert torch.equal(cold_fold, eq2.fold_matrix)
    print('rollup cache: bit-identical OK')


def test_boundary_bucketing_cache():
    from deepstack.nets import next_round_value as nrv

    board = ct.canonicalize_board(torch.tensor([0, 4, 8], dtype=torch.long))
    key = ct.board_to_key(board)
    path = nrv._disk_cache_path(key)
    if os.path.exists(path):
        os.remove(path)

    cold = nrv.get_boundary_bucketing(board)  # cold: compute + persist
    assert os.path.exists(path), 'boundary bucketing cache file not written'

    nrv._NEXT_ROUND_CACHE.clear()             # force the disk path
    warm = nrv.get_boundary_bucketing(board)
    assert torch.equal(cold['next_boards'], warm['next_boards'])
    assert cold['board_count'] == warm['board_count']
    assert torch.equal(cold['_bucket_idx'], warm['_bucket_idx']), \
        'bucket indices differ after disk-cache reload'
    assert torch.equal(cold['_valid_mask'], warm['_valid_mask'])
    assert cold['_weight'] == warm['_weight']
    print('boundary bucketing cache: bit-identical OK')


if __name__ == '__main__':
    test_rollup_cache()
    test_boundary_bucketing_cache()
    print('OK')
