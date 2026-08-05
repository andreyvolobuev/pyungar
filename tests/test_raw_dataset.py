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


_BOARDS = ['Kd8s3h2c', 'AhAdAc2s', '7c7d2h9s', 'QsJsTs9s',
           '2s3h7hQh', 'TdTs4c9h', 'JcJd5s6h', '9s8s7s2d']


def _write_raw(directory, n=4, pots=None, split='train', seed=0,
               stem='000', boards=None, sparse_ranges=False):
    """Write one `turn_{split}_{stem}.raw.pt` batch. Defaults are exactly the
    brief's original fixture (split='train', seed=0, pots=[300,600,2000,6000]);
    the rest are additive, for fix-round regression coverage.

    `boards` gives one board string per row (default: one board for all rows).
    `sparse_ranges` zeroes most of the range so buckets with NO range mass
    exist, which is the branch card_value_to_bucket_value falls back on.
    """
    hc = card_tools.HAND_COUNT
    torch.manual_seed(seed)
    if boards is None:
        boards = ['Kd8s3h2c'] * n
    board_rows = torch.stack([
        card_tools.canonicalize_board(card_tools.string_to_board(b))
        for b in boards[:n]]).cpu()
    if pots is None:
        base = [300.0, 600.0, 2000.0, 6000.0]
        # Cycle rather than slice-and-truncate: base[:n] silently returns
        # fewer than n rows once n > len(base), leaving `pot` shorter than
        # every other tensor in the payload (a real bug hit while writing
        # this helper's fix-round-1 callers with n=5/8 -- caught by the
        # resulting sample-count mismatch, not a subtlety worth re-hiding).
        pots = [base[i % len(base)] for i in range(n)]
    ranges = torch.rand(n, hc)
    if sparse_ranges:
        ranges[ranges < 0.9] = 0.0
    payload = {
        'board': board_rows,
        'p1_range': ranges,
        'p2_range': ranges.clone(),
        'p1_cfv': torch.randn(n, hc) * 100.0,
        'p2_cfv': torch.randn(n, hc) * 100.0,
        'pot': torch.tensor(pots),
    }
    path = os.path.join(directory, f'turn_{split}_{stem}.raw.pt')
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


def _real_layout_corpus(tmp_path, monkeypatch, train_rows=8, valid_rows=4):
    """The layout the pipeline really produces: every file is
    turn_train_<stem>.raw.pt, and the held-out split is the frozen basename
    list — never a turn_valid_*.raw.pt file."""
    data_dir = tmp_path / 'data'
    list_dir = tmp_path / 'work'
    data_dir.mkdir()
    list_dir.mkdir()
    _write_raw(str(data_dir), n=train_rows, stem='boardA',
               boards=[_BOARDS[0]] * train_rows)
    _write_raw(str(data_dir), n=valid_rows, stem='boardB', seed=1,
               boards=[_BOARDS[1]] * valid_rows)
    with open(list_dir / 'turn_valid_basenames.txt', 'w') as handle:
        handle.write('boardB\n')
    monkeypatch.setattr(settings, 'valid_basenames_directory', str(list_dir))
    monkeypatch.setattr(settings, 'model_directory', str(tmp_path / 'models'))
    return data_dir


def test_raw_training_validates_on_the_frozen_split(tmp_path, monkeypatch, capsys):
    """Regression (C1): --raw with validation resolved the valid split by
    globbing turn_valid_*.raw.pt, which the pipeline never writes — so it
    raised 'No raw samples at .../turn_valid_*.raw.pt' on a corpus that has
    a perfectly good held-out split.
    """
    from deepstack.training.train import train

    data_dir = _real_layout_corpus(tmp_path, monkeypatch)
    assert not list(data_dir.glob('turn_valid_*.raw.pt'))

    train(street=settings.TURN, data_dir=str(data_dir), epoch_count=1,
          batch_size=4, tag='raw_valid_test', validate=True, use_raw=True)

    out = capsys.readouterr().out
    assert 'Streaming raw samples: 8 train, 4 valid' in out
    assert re.search(r'valid=\d', out), 'no held-out validation actually ran'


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

    data_dir = _real_layout_corpus(tmp_path, monkeypatch)
    model_dir = tmp_path / 'models'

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


# ---------------------------------------------------------------------------
# Equality with the reference under the cases that would expose a divergence.
#
# The streaming path no longer calls BucketConversion: caching its three dense
# (1326, k) matrices is 17.9 MiB per board (measured), which across 16,432 turn
# boards is ~244 GiB. It reimplements the same arithmetic from the per-board
# bucket index vector (~26 KiB). That makes the equality assertions below the
# only thing standing between a refactor and silently training the network on
# different numbers.
# ---------------------------------------------------------------------------


def _reference(prefix, k=None):
    k = k or settings.bucket_count
    _bucketize_one_file(prefix + '_000.raw.pt', k, force=True, verbose=False)
    return tuple(torch.load(prefix + f'_000.{name}.pt', weights_only=True)
                 for name in ('inputs', 'targets', 'mask'))


def test_matches_reference_with_several_boards_in_one_file():
    """One file, many boards — the shape the older batched generator wrote.

    A per-board cache that keyed on anything but the row's own board (or an
    index vector reused across rows) would pass the single-board fixture and
    fail here.
    """
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=4, boards=_BOARDS[:4])
        want_in, want_tgt, want_mask = _reference(prefix)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)
        # The fixture must really contain distinct boards, or this test is
        # the single-board one under another name.
        assert len({tuple(row.tolist()) for row in
                    torch.load(prefix + '_000.raw.pt',
                               weights_only=True)['board']}) == 4


def test_matches_reference_when_buckets_have_no_range_mass():
    """Exercises the fallback branch of card_value_to_bucket_value.

    With a sparse range most populated buckets carry zero mass, so the target
    is the UNWEIGHTED bucket mean rather than the range-weighted one. An
    implementation that only did the weighted branch (or divided by a clamped
    zero) matches everywhere else and diverges exactly here.
    """
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=4, boards=_BOARDS[:4],
                            sparse_ranges=True)
        want_in, want_tgt, want_mask = _reference(prefix)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        # The fixture genuinely reaches the fallback: some bucket is populated
        # (mask 1) while its range mass is 0.
        k = settings.bucket_count
        zero_mass_populated = ((want_mask[:, :k] > 0) &
                               (want_in[:, :k] == 0)).sum()
        assert int(zero_mass_populated) > 0, 'fallback branch not exercised'
        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)


def test_matches_reference_across_the_pot_clamp_boundary():
    """Pots below, at and above the 1.0 clamp, with extreme CFV magnitudes."""
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=4, boards=_BOARDS[:4],
                            pots=[0.3, 1.0, 100.0, 20000.0])
        want_in, want_tgt, want_mask = _reference(prefix)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)


def test_iter_epoch_matches_batch_row_for_row():
    """The epoch iterator must yield the same numbers `batch` does.

    `batch` is what the equality-with-the-reference tests above check, so this
    is what transfers that guarantee to the path training actually uses.
    """
    with tempfile.TemporaryDirectory() as directory:
        for i in range(4):
            _write_raw(directory, n=3, stem=f'{i:03d}', seed=i,
                       boards=[_BOARDS[i]] * 3)
        prefix = os.path.join(directory, 'turn_train')
        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        want_in, want_tgt, want_mask = dataset.batch(torch.arange(len(dataset)))

        rows = []
        for batch_in, batch_tgt, batch_mask in dataset.iter_epoch(
                5, shuffle=False):
            rows.append((batch_in, batch_tgt, batch_mask))
        got_in = torch.cat([r[0] for r in rows])
        got_tgt = torch.cat([r[1] for r in rows])
        got_mask = torch.cat([r[2] for r in rows])

        # shuffle=False must also preserve batch COMPOSITION: exactly
        # range(0, n, batch_size), so a streamed validation loss stays
        # comparable to the pre-materialized one.
        assert [r[0].shape[0] for r in rows] == [5, 5, 2]
        assert torch.equal(got_in, want_in)
        assert torch.equal(got_tgt, want_tgt)
        assert torch.equal(got_mask, want_mask)


# ---------------------------------------------------------------------------
# Read amplification and resident set.
# ---------------------------------------------------------------------------


def _count_loads(monkeypatch):
    calls = []
    real_load = torch.load

    def counting_load(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get('f'))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', counting_load)
    return calls


def test_epoch_loads_each_file_once(tmp_path, monkeypatch):
    """One torch.load per FILE per epoch, not per (file, batch) pair.

    Before file-major iteration a shuffled batch did one load per distinct
    file it touched — measured 35 loads for a 64-sample batch over 40 files,
    ~125x read amplification at real scale (about 5.5 TB per turn epoch).
    """
    n_files, rows, batch_size = 12, 4, 6
    for i in range(n_files):
        _write_raw(str(tmp_path), n=rows, stem=f'{i:03d}', seed=i,
                   boards=[_BOARDS[i % len(_BOARDS)]] * rows)
    prefix = str(tmp_path / 'turn_train')
    dataset = RawBucketDataset(prefix, settings.bucket_count,
                               torch.device('cpu'), window_files=4)

    calls = _count_loads(monkeypatch)
    n_batches = 0
    for _ in dataset.iter_epoch(batch_size):
        n_batches += 1

    assert n_batches >= 8, 'fixture must produce many batches to be meaningful'
    assert len(calls) == n_files, (
        f'{len(calls)} loads for {n_files} files over {n_batches} batches; '
        f'per-batch loading would be up to {n_files * n_batches}')


def test_construction_does_not_read_every_file(tmp_path, monkeypatch):
    """Row counts come from the sidecar manifest, not a full corpus read.

    Reading payload['pot'].shape[0] per file at construction is a full 41.6
    GiB read before epoch 1 on the real corpus.
    """
    n_files = 6
    for i in range(n_files):
        _write_raw(str(tmp_path), n=3, stem=f'{i:03d}', seed=i)
    prefix = str(tmp_path / 'turn_train')

    cold = _count_loads(monkeypatch)
    RawBucketDataset(prefix, settings.bucket_count, torch.device('cpu'))
    assert len(cold) == n_files, 'cold start must count rows once per file'
    cold.clear()

    warm = RawBucketDataset(prefix, settings.bucket_count,
                            torch.device('cpu'))
    assert len(cold) == 0, f'warm start re-read {len(cold)} files'
    assert len(warm) == n_files * 3


def test_manifest_is_invalidated_when_a_file_changes(tmp_path, monkeypatch):
    """A regenerated file with the same name must not keep a stale count."""
    _write_raw(str(tmp_path), n=3, stem='000')
    prefix = str(tmp_path / 'turn_train')
    assert len(RawBucketDataset(prefix, settings.bucket_count,
                                torch.device('cpu'))) == 3

    os.utime(prefix + '_000.raw.pt', (0, 0))
    _write_raw(str(tmp_path), n=7, stem='000')

    assert len(RawBucketDataset(prefix, settings.bucket_count,
                                torch.device('cpu'))) == 7


def test_board_index_cache_stays_bounded(tmp_path):
    """The per-board cache must be an LRU, not an unbounded dict.

    It used to hold BucketConversion objects — 17.9 MiB each, ~244 GiB across
    the 16,432 turn boards — with strong references, so the global
    bucket_conversion LRU could not evict anything either.
    """
    n_files = 8
    for i in range(n_files):
        _write_raw(str(tmp_path), n=2, stem=f'{i:03d}', seed=i,
                   boards=[_BOARDS[i]] * 2)
    prefix = str(tmp_path / 'turn_train')
    dataset = RawBucketDataset(prefix, settings.bucket_count,
                               torch.device('cpu'), window_files=8,
                               index_cache_max=3)

    for _ in dataset.iter_epoch(4):
        assert len(dataset._index_cache) <= 3

    assert len(dataset._index_cache) <= 3


def test_epoch_shuffles_rows_and_spans_many_boards(tmp_path):
    """Batches must not be in file order, and must span many boards.

    Samples sharing a board share its bucketing, so a run that silently
    emitted sorted or single-board batches would look fine while training on
    strongly correlated mini-batches.
    """
    n_files, rows, batch_size = 16, 4, 8
    for i in range(n_files):
        _write_raw(str(tmp_path), n=rows, stem=f'{i:03d}', seed=i,
                   boards=[_BOARDS[i % len(_BOARDS)]] * rows)
    prefix = str(tmp_path / 'turn_train')
    dataset = RawBucketDataset(prefix, settings.bucket_count,
                               torch.device('cpu'), window_files=n_files)

    torch.manual_seed(0)
    # Identify each row by its pot feature + first bucket mass: enough to tell
    # rows apart without reaching into private state.
    seen_order = []
    boards_per_batch = []
    for batch_in, _tgt, batch_mask in dataset.iter_epoch(batch_size):
        seen_order.extend(float(v) for v in batch_in[:, -1])
        # mask is a pure function of the board, so distinct mask rows are
        # distinct boards.
        boards_per_batch.append(len({tuple(row.tolist())
                                     for row in batch_mask}))

    assert len(seen_order) == n_files * rows
    sequential = []
    for batch_in, _t, _m in dataset.iter_epoch(batch_size, shuffle=False):
        sequential.extend(float(v) for v in batch_in[:, -1])
    assert seen_order != sequential, 'epoch order matched file order exactly'
    assert min(boards_per_batch) >= 4, (
        f'a batch of {batch_size} spanned only {min(boards_per_batch)} '
        f'boards out of {len(_BOARDS)} available')
