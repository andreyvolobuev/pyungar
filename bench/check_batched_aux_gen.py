#!/usr/bin/env python3
"""Batched aux (preflop) generation vs the single-sample reference path.

Correctness contract: aux_batch(...) produces, for every sample i, exactly
the (inputs, targets, mask) row that generate_aux_data_direct's per-sample
code would produce: nrv.get_value + bucket conversion (169 hand types).

The equivalence does not need a trained flop net or real centroids: the test
quick-fits temporary flop centroids, uses an untrained flop-sized net, and
shrinks the enumerated flop set — both paths see identical artifacts.

Usage:
    cd deepstack_nlhe
    DEEPSTACK_DEVICE=cpu venv/bin/python test_batched_aux_gen.py
"""

import os
import sys
import time
import tempfile

os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.buckets import bucketer

HC = ct.HAND_COUNT
N_TEST_FLOPS = 20
RESULTS = []


def check(name, ok, extra=""):
    RESULTS.append(ok)
    print(("  PASS " if ok else "  FAIL ") + name + (("  " + extra) if extra else ""))
    return ok


class _RandomNet:
    """Duck-typed stand-in for ValueNn: deterministic untrained flop net."""

    def __init__(self):
        from deepstack.nets.net_builder import build_net
        torch.manual_seed(123)
        self.model = build_net(bucket_count=settings.bucket_count).to(
            settings.device).eval()

    def get_value(self, inputs, outputs):
        with torch.no_grad():
            outputs.copy_(self.model(inputs))


def main():
    from deepstack.datagen.batched_aux_gen import aux_batch

    tmpdir = tempfile.mkdtemp(prefix='aux_test_buckets_')
    settings.bucket_directory = tmpdir

    # Shrink the flop enumeration — both reference and batched see the same set.
    all_flops = ct.get_next_round_boards(torch.tensor([], dtype=torch.long))
    test_flops = all_flops[:N_TEST_FLOPS]
    real_next = ct.get_next_round_boards

    def fake_next(board):
        if board is None or board.numel() == 0:
            return test_flops
        return real_next(board)

    ct.get_next_round_boards = fake_next
    try:
        print('quick-fitting temporary flop centroids...')
        t0 = time.time()
        bucketer.fit_global_buckets(settings.FLOP, n_boards=4,
                                    max_fit_points=4000,
                                    k=settings.bucket_count,
                                    max_iters=5, seed=1, save=True)
        print(f'  {time.time()-t0:.0f}s')

        from deepstack.nets.next_round_value import NextRoundValue
        from deepstack.buckets.bucket_conversion import BucketConversion
        from deepstack.cards.range_generator import RangeGenerator

        empty = torch.tensor([], dtype=torch.long)
        flop_nn = _RandomNet()
        print('NextRoundValue init over test flops...')
        t0 = time.time()
        nrv = NextRoundValue(flop_nn, empty)
        print(f'  {nrv.board_count} flops, {time.time()-t0:.0f}s')
        check('test flop set in use', nrv.board_count == N_TEST_FLOPS)

        conv = BucketConversion(bucket_count=settings.aux_bucket_count)
        conv.set_board(empty)

        torch.manual_seed(7)
        S = 5
        rg = RangeGenerator()
        rg.set_board(empty)
        ranges = torch.zeros(2, S, HC, dtype=settings.dtype,
                             device=settings.device)
        rg.generate_range(ranges[0])
        rg.generate_range(ranges[1])
        ranges_b = ranges.permute(1, 0, 2).contiguous()        # [S, 2, HC]
        pots = torch.tensor([150.0, 300.0, 1200.0, 5000.0, 18000.0],
                            dtype=settings.dtype, device=settings.device)

        t0 = time.time()
        inputs, targets, masks = aux_batch(nrv, conv, ranges_b, pots)
        print(f'batched aux_batch: {time.time()-t0:.1f}s')

        bc = settings.aux_bucket_count
        check('inputs shape', tuple(inputs.shape) == (S, 2 * bc + 1))
        check('targets shape', tuple(targets.shape) == (S, 2 * bc))

        # Reference: replicate generate_aux_data_direct's per-sample math.
        worst_in, worst_t = 0.0, 0.0
        full_mask = conv.get_possible_bucket_mask().repeat(2)
        for i in range(S):
            cfvs = nrv.get_value(ranges_b[i], empty, float(pots[i]))  # (2, HC)
            in1 = conv.card_range_to_bucket_range(ranges_b[i, 0].unsqueeze(0))
            in2 = conv.card_range_to_bucket_range(ranges_b[i, 1].unsqueeze(0))
            t1 = conv.card_value_to_bucket_value(
                cfvs[0].unsqueeze(0), ranges_b[i, 0].unsqueeze(0))
            t2 = conv.card_value_to_bucket_value(
                cfvs[1].unsqueeze(0), ranges_b[i, 1].unsqueeze(0))
            ref_in = torch.cat([in1.squeeze(0), in2.squeeze(0),
                                torch.tensor([float(pots[i]) / settings.stack])])
            ref_t = torch.cat([t1.squeeze(0), t2.squeeze(0)])
            worst_in = max(worst_in, float((inputs[i] - ref_in).abs().max()))
            worst_t = max(worst_t, float((targets[i] - ref_t).abs().max()))
            check(f'sample {i} mask', bool(torch.equal(masks[i], full_mask)))

        check('inputs == reference', worst_in < 1e-5, f'max diff={worst_in:.2e}')
        check('targets == reference', worst_t < 1e-5, f'max diff={worst_t:.2e}')

        # Parallel bucket-table build must equal the sequential build.
        from deepstack.datagen.batched_aux_gen import build_preflop_table
        print('bucket table: sequential vs 2 workers...')
        t0 = time.time()
        idx_seq, val_seq = build_preflop_table(test_flops, workers=1)
        idx_par, val_par = build_preflop_table(test_flops, workers=2)
        print(f'  {time.time()-t0:.0f}s')
        check('parallel table == sequential',
              bool(torch.equal(idx_seq, idx_par)
                   and torch.equal(val_seq, val_par)))
        check('table matches NRV assignments',
              bool(torch.equal(idx_seq.long().to(nrv._bucket_idx.device)
                               * (val_seq.to(nrv._bucket_idx.device)),
                               nrv._bucket_idx
                               * (nrv._valid_mask > 0))))
    finally:
        ct.get_next_round_boards = real_next

    n_pass = sum(RESULTS)
    print(f'\n{n_pass}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
