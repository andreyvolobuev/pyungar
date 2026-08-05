"""Streaming bucketization must equal the pre-materialized path exactly."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import _bucketize_one_file
from deepstack.training.raw_dataset import RawBucketDataset


def _write_raw(directory, n=4):
    board = card_tools.canonicalize_board(
        card_tools.string_to_board('Kd8s3h2c'))
    hc = card_tools.HAND_COUNT
    torch.manual_seed(0)
    payload = {
        'board': board.unsqueeze(0).repeat(n, 1).cpu(),
        'p1_range': torch.rand(n, hc),
        'p2_range': torch.rand(n, hc),
        'p1_cfv': torch.randn(n, hc) * 100.0,
        'p2_cfv': torch.randn(n, hc) * 100.0,
        'pot': torch.tensor([300.0, 600.0, 2000.0, 6000.0][:n]),
    }
    path = os.path.join(directory, 'turn_train_000.raw.pt')
    torch.save(payload, path)
    return os.path.join(directory, 'turn_train')


def test_matches_pre_materialized_bucketization():
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory)
        _bucketize_one_file(prefix + '_000.raw.pt',
                            settings.bucket_count, force=True, verbose=False)
        want_in = torch.load(prefix + '_000.inputs.pt', weights_only=True)
        want_tgt = torch.load(prefix + '_000.targets.pt', weights_only=True)
        want_mask = torch.load(prefix + '_000.mask.pt', weights_only=True)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        assert len(dataset) == want_in.shape[0]
        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)


def test_shapes_follow_the_bucket_count():
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=2)
        # k must be >= the currently-fit global turn centroid count (1000 in
        # this repo; max assigned index 967 on this board) or BucketConversion
        # raises IndexError scattering a real bucket index into a too-narrow
        # matrix — a pre-existing coupling in bucket_conversion.py/bucketer.py
        # (bucket_count sizes the matrix; assignment comes from whatever is
        # persisted on disk), independent of RawBucketDataset. 4000 is one of
        # the target counts this task exists to unlock and is safely above
        # that range, so this still isolates the shape math under test.
        k = 4000
        dataset = RawBucketDataset(prefix, k, torch.device('cpu'))
        inputs, targets, mask = dataset.batch(torch.tensor([0, 1]))

        assert inputs.shape == (2, 2 * k + 1)
        assert targets.shape == (2, 2 * k)
        assert mask.shape == (2, 2 * k)
