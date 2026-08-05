"""Verify the raw -> bucketized conversion matches a direct reference.

The expensive CFR solve writes RAW card-level samples; bucketize_raw_prefix
must reproduce exactly the (input, target, mask) tensors that train.py expects
(same formula the old inline data_generation used), just with the fixed global
buckets.
"""

import os
import sys
import tempfile
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.datagen import data_generation as dg

HC = card_tools.HAND_COUNT


def _make_raw_batch(n, street, seed=0):
    g = torch.Generator().manual_seed(seed)
    num_bc = settings.board_cards_cumulative[street]
    boards, p1r, p2r, p1c, p2c, pots = [], [], [], [], [], []
    for s in range(n):
        # distinct random valid board
        perm = torch.randperm(settings.card_count, generator=g)[:num_bc]
        board = card_tools.canonicalize_board(perm.to(torch.long))
        valid = card_tools.get_possible_hand_indexes(board).cpu()
        r1 = torch.rand(HC, generator=g) * valid
        r2 = torch.rand(HC, generator=g) * valid
        boards.append(board)
        p1r.append(r1 / r1.sum())
        p2r.append(r2 / r2.sum())
        p1c.append((torch.rand(HC, generator=g) - 0.5) * 1000 * valid)
        p2c.append((torch.rand(HC, generator=g) - 0.5) * 1000 * valid)
        pots.append(float(200 + s * 137))
    return {
        'board': torch.stack(boards).to(torch.long),
        'p1_range': torch.stack(p1r).to(settings.dtype),
        'p2_range': torch.stack(p2r).to(settings.dtype),
        'p1_cfv': torch.stack(p1c).to(settings.dtype),
        'p2_cfv': torch.stack(p2c).to(settings.dtype),
        'pot': torch.tensor(pots, dtype=settings.dtype),
    }


def test_bucketize_matches_reference():
    bucketer.reset_centroid_cache()
    n = 6
    raw = _make_raw_batch(n, settings.TURN, seed=7)
    bc = settings.bucket_count

    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, 'turn_train')
        torch.save(raw, prefix + '_0001.raw.pt')

        assert dg.count_existing_raw_samples(prefix) == n
        assert dg.bucketize_raw_prefix(prefix, force=True, verbose=False) == 1

        inputs = torch.load(prefix + '_0001.inputs.pt', weights_only=True)
        targets = torch.load(prefix + '_0001.targets.pt', weights_only=True)
        masks = torch.load(prefix + '_0001.mask.pt', weights_only=True)

        assert inputs.shape == (n, 2 * bc + 1)
        assert targets.shape == (n, 2 * bc)
        assert masks.shape == (n, 2 * bc)

        # Reference: replicate the conversion sample-by-sample.
        conv = BucketConversion(bucket_count=bc)
        dev = settings.device
        for i in range(n):
            conv.set_board(raw['board'][i])
            pot = float(raw['pot'][i])
            r1 = raw['p1_range'][i].to(dev).unsqueeze(0)
            r2 = raw['p2_range'][i].to(dev).unsqueeze(0)
            exp_in1 = conv.card_range_to_bucket_range(r1).squeeze(0).cpu()
            exp_in2 = conv.card_range_to_bucket_range(r2).squeeze(0).cpu()
            c1 = (raw['p1_cfv'][i].to(dev) / max(pot, 1.0)).unsqueeze(0)
            c2 = (raw['p2_cfv'][i].to(dev) / max(pot, 1.0)).unsqueeze(0)
            exp_t1 = conv.card_value_to_bucket_value(c1, r1).squeeze(0).cpu()
            exp_t2 = conv.card_value_to_bucket_value(c2, r2).squeeze(0).cpu()
            exp_mask = conv.get_possible_bucket_mask().repeat(2).cpu()

            assert torch.allclose(inputs[i, :bc], exp_in1, atol=1e-5)
            assert torch.allclose(inputs[i, bc:2 * bc], exp_in2, atol=1e-5)
            assert abs(float(inputs[i, -1]) - pot / settings.stack) < 1e-6
            assert torch.allclose(targets[i, :bc], exp_t1, atol=1e-5)
            assert torch.allclose(targets[i, bc:2 * bc], exp_t2, atol=1e-5)
            assert torch.allclose(masks[i], exp_mask, atol=1e-6)

        # Each player's bucket range must conserve probability mass (~1.0).
        for i in range(n):
            assert abs(float(inputs[i, :bc].sum()) - 1.0) < 1e-4
            assert abs(float(inputs[i, bc:2 * bc].sum()) - 1.0) < 1e-4
    print("raw->bucketize reference match OK")


if __name__ == "__main__":
    test_bucketize_matches_reference()
    print("OK")
