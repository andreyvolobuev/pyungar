"""Streaming bucketization must equal the pre-materialized path exactly."""

import csv
import os
import re
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import _bucketize_one_file
from deepstack.training.raw_dataset import RawBucketDataset


def _write_raw(directory, n=4, pots=None, split='train', seed=0):
    """Write one `turn_{split}_000.raw.pt` batch. Defaults are exactly the
    brief's original fixture (split='train', seed=0, pots=[300,600,2000,6000]);
    `pots`/`split`/`seed` are additive, for fix-round regression coverage."""
    board = card_tools.canonicalize_board(
        card_tools.string_to_board('Kd8s3h2c'))
    hc = card_tools.HAND_COUNT
    torch.manual_seed(seed)
    if pots is None:
        base = [300.0, 600.0, 2000.0, 6000.0]
        # Cycle rather than slice-and-truncate: base[:n] silently returns
        # fewer than n rows once n > len(base), leaving `pot` shorter than
        # every other tensor in the payload (a real bug hit while writing
        # this helper's fix-round-1 callers with n=5/8 -- caught by the
        # resulting sample-count mismatch, not a subtlety worth re-hiding).
        pots = [base[i % len(base)] for i in range(n)]
    payload = {
        'board': board.unsqueeze(0).repeat(n, 1).cpu(),
        'p1_range': torch.rand(n, hc),
        'p2_range': torch.rand(n, hc),
        'p1_cfv': torch.randn(n, hc) * 100.0,
        'p2_cfv': torch.randn(n, hc) * 100.0,
        'pot': torch.tensor(pots),
    }
    path = os.path.join(directory, f'turn_{split}_000.raw.pt')
    torch.save(payload, path)
    return os.path.join(directory, f'turn_{split}')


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


def test_pot_clamp_matches_reference_scope():
    """Regression (fix round 1): the pot clamp must guard ONLY the
    CFV-normalization divisor, never the input pot feature -- matching
    _bucketize_one_file exactly (data_generation.py clamps `pot_sel` for
    targets but writes the raw, unclamped pot into `inputs[..., -1]`). A
    prior version of RawBucketDataset clamped one shared `pot` variable used
    for both. Unreachable through real generated data (the pot sampler's
    floor is 100 chips) but would silently break "byte-comparable" the
    moment it became reachable, so it is pinned down directly here rather
    than only trusted to the general equality test.
    """
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=3, pots=[0.3, 1.0, 50.0])
        _bucketize_one_file(prefix + '_000.raw.pt',
                            settings.bucket_count, force=True, verbose=False)
        want_in = torch.load(prefix + '_000.inputs.pt', weights_only=True)
        want_tgt = torch.load(prefix + '_000.targets.pt', weights_only=True)
        want_mask = torch.load(prefix + '_000.mask.pt', weights_only=True)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)

        # Pin down the exact quantity for the sub-1.0 pot: the input feature
        # must be the RAW pot (0.3/stack), not the clamped one (1.0/stack) --
        # first against the reference itself (sanity-checks this test's own
        # premise), then against RawBucketDataset.
        assert abs(float(want_in[0, -1]) - 0.3 / settings.stack) < 1e-9
        assert abs(float(got_in[0, -1]) - 0.3 / settings.stack) < 1e-9


def test_extra_prefixes_folds_additional_raw_splits_in():
    """extra_prefixes must fold another split's raw files in as if they were
    part of `prefix`, usably (not just counted) -- the mechanism train.py
    uses to fold a valid split into training under validate=False."""
    with tempfile.TemporaryDirectory() as directory:
        train_prefix = _write_raw(directory, n=5, split='train')
        valid_prefix = _write_raw(directory, n=3, split='valid', seed=1)

        dataset = RawBucketDataset(train_prefix, settings.bucket_count,
                                   torch.device('cpu'),
                                   extra_prefixes=[valid_prefix])
        assert len(dataset) == 8

        inputs, targets, mask = dataset.batch(torch.arange(len(dataset)))
        assert inputs.shape == (8, 2 * settings.bucket_count + 1)
        assert targets.shape == (8, 2 * settings.bucket_count)
        assert mask.shape == (8, 2 * settings.bucket_count)
        # Every folded-in row carries real range mass (not a zero/placeholder
        # row silently substituted for the harder-to-reach valid-file rows).
        for row in range(8):
            assert float(inputs[row, :settings.bucket_count].sum()) > 0.5
            assert float(inputs[row, settings.bucket_count:2 * settings.bucket_count].sum()) > 0.5


def test_extra_prefixes_absent_is_not_an_error():
    """A bootstrap run before any valid split has been generated must behave
    like plain training on the train split alone, not raise."""
    with tempfile.TemporaryDirectory() as directory:
        train_prefix = _write_raw(directory, n=4, split='train')
        missing_valid_prefix = os.path.join(directory, 'turn_valid')

        dataset = RawBucketDataset(train_prefix, settings.bucket_count,
                                   torch.device('cpu'),
                                   extra_prefixes=[missing_valid_prefix])
        assert len(dataset) == 4


def test_bootstrap_streaming_folds_valid_in_and_labels_train(tmp_path, monkeypatch, capsys):
    """Regression (fix round 1): `--raw --no-valid` (use_raw=True,
    validate=False) with a real valid split present on disk -- the normal
    state after any earlier make_valid_split -- must behave like the
    non-streaming bootstrap path: all data folded into training, no held-out
    validation, and the printed summary genuinely reflects TRAIN loss. Before
    the fix, train.py built `valid_source` unconditionally of `validate`, so
    this exact scenario silently ran held-out validation instead and printed
    a validation-derived number under a "Best train loss" label.
    """
    from deepstack.training.train import train

    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    _write_raw(str(data_dir), n=8, split='train')
    _write_raw(str(data_dir), n=4, split='valid', seed=1)

    model_dir = tmp_path / 'models'
    monkeypatch.setattr(settings, 'model_directory', str(model_dir))

    train(street=settings.TURN, data_dir=str(data_dir), epoch_count=2,
         batch_size=4, tag='bootstrap_stream_test', validate=False,
         use_raw=True)

    out = capsys.readouterr().out

    # All 8 + 4 = 12 raw samples were folded into ONE training stream --
    # nothing held out, nothing silently wasted.
    assert 'Streaming raw samples: 12 train' in out
    assert 'Validation samples: 0' in out

    # No epoch line shows a real validation number.
    assert 'valid=   n/a' in out
    assert not re.search(r'valid=\d', out)

    # CSV: valid_loss column must be empty for every epoch -- no held-out
    # validation ran, despite a real valid split existing on disk.
    log_path = model_dir / 'turn_bootstrap_stream_test_training_log.csv'
    with open(log_path) as f:
        rows = list(csv.reader(f))
    header, data_rows = rows[0], rows[1:]
    valid_col = header.index('valid_loss')
    train_col = header.index('train_loss')
    assert len(data_rows) == 2
    for row in data_rows:
        assert row[valid_col] == ''

    # The printed "best" must genuinely be the best TRAIN loss, not a
    # validation number smuggled in under a 'train' label.
    expected_best = min(float(row[train_col]) for row in data_rows)
    match = re.search(r'Best train loss: ([\d.]+)', out)
    assert match is not None, out
    assert abs(float(match.group(1)) - expected_best) < 1e-5
    assert 'Best valid loss' not in out
