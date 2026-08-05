"""The train/valid split lives in a frozen basename list, not in filenames.

Generation writes EVERY raw sample as ``{street}_train_*.raw.pt`` — one file
per board for scripts/gen_turns_queue.py, numbered chunks for the older
batched generator. deepstack/training/make_valid_split.py holds out the
validation set afterwards by renaming the BUCKETIZED triples whose basenames
appear in the committed data/turn_work/{street}_valid_basenames.txt.

So ``{street}_valid_*.raw.pt`` never exists, and every tool that wants the
held-out raw samples has to redo that basename match. These tests pin the one
shared helper that does it, plus the bench's sampling on top of it.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import resolve_raw_split

import bench.abstraction_floor as abstraction_floor


_BOARDS = ['Kd8s3h2c', 'AhAdAc2s', '7c7d2h9s', 'QsJsTs9s',
           '2s3h7hQh', 'TdTs4c9h', 'JcJd5s6h', '9s8s7s2d']


def _write_raw(directory, stem, board_str, rows=1, street='turn'):
    board = card_tools.canonicalize_board(card_tools.string_to_board(board_str))
    hc = card_tools.HAND_COUNT
    payload = {
        'board': board.unsqueeze(0).repeat(rows, 1).cpu(),
        'pot': torch.full((rows,), 600.0),
        'p1_range': torch.rand(rows, hc),
        'p2_range': torch.rand(rows, hc),
        'p1_cfv': torch.randn(rows, hc) * 100.0,
        'p2_cfv': torch.randn(rows, hc) * 100.0,
    }
    path = os.path.join(directory, f'{street}_train_{stem}.raw.pt')
    torch.save(payload, path)
    return path


def _freeze(list_dir, stems, street='turn'):
    os.makedirs(list_dir, exist_ok=True)
    path = os.path.join(list_dir, f'{street}_valid_basenames.txt')
    with open(path, 'w') as handle:
        for stem in stems:
            handle.write(stem + '\n')
    return path


def _corpus(tmp_path, n_files=4, rows=1, held_out=('b1',)):
    data_dir = tmp_path / 'train_samples'
    list_dir = tmp_path / 'work'
    data_dir.mkdir()
    for i in range(n_files):
        _write_raw(str(data_dir), f'b{i}', _BOARDS[i % len(_BOARDS)],
                   rows=rows)
    _freeze(str(list_dir), held_out)
    return str(data_dir), str(list_dir)


def test_split_partitions_train_files_by_frozen_basenames(tmp_path):
    data_dir, list_dir = _corpus(tmp_path, n_files=4, held_out=('b1', 'b3'))

    split = resolve_raw_split(data_dir, 'turn', list_dir=list_dir)

    assert [os.path.basename(p) for p in split.valid] == [
        'turn_train_b1.raw.pt', 'turn_train_b3.raw.pt']
    assert [os.path.basename(p) for p in split.train] == [
        'turn_train_b0.raw.pt', 'turn_train_b2.raw.pt']
    assert split.listed == 2 and split.missing == 0


def test_valid_split_is_not_a_glob_for_valid_raw_files(tmp_path):
    """Regression (C1): the corpus contains NO {street}_valid_*.raw.pt.

    bench/abstraction_floor.py, train.py --raw and scripts/inventory_raw.py
    all used to resolve the split by globbing that pattern, which matches
    nothing here — the bench then exited with the very message that was
    accepted as its verification.
    """
    data_dir, list_dir = _corpus(tmp_path, n_files=4, held_out=('b2',))

    split = resolve_raw_split(data_dir, 'turn', list_dir=list_dir)

    assert not [p for p in os.listdir(data_dir) if p.startswith('turn_valid')]
    assert len(split.valid) == 1, 'frozen basename must resolve to a raw file'


def test_absent_frozen_list_keeps_everything_as_train_and_says_so(tmp_path):
    data_dir = tmp_path / 'train_samples'
    data_dir.mkdir()
    _write_raw(str(data_dir), 'b0', _BOARDS[0])

    split = resolve_raw_split(str(data_dir), 'turn',
                              list_dir=str(tmp_path / 'nowhere'))

    assert len(split.train) == 1 and split.valid == []
    assert not split.has_frozen_list
    assert 'no frozen valid list' in split.describe()


def test_listed_basename_without_a_raw_file_is_counted(tmp_path):
    data_dir, list_dir = _corpus(tmp_path, n_files=2,
                                 held_out=('b1', 'ghost', 'phantom'))

    split = resolve_raw_split(data_dir, 'turn', list_dir=list_dir)

    assert split.missing == 2
    assert len(split.valid) == 1
    assert '2 listed basename(s) have no raw file' in split.describe()


def test_legacy_valid_raw_files_are_included_and_flagged(tmp_path):
    """If a legacy corpus DOES have valid raws, using them silently would
    mean the acceptance gate compares against a different sample set than the
    baseline it is gated on. They are used, and reported."""
    data_dir, list_dir = _corpus(tmp_path, n_files=2, held_out=('b1',))
    legacy = os.path.join(data_dir, 'turn_valid_legacy.raw.pt')
    torch.save(torch.load(os.path.join(data_dir, 'turn_train_b0.raw.pt'),
                          weights_only=True), legacy)

    split = resolve_raw_split(data_dir, 'turn', list_dir=list_dir)

    assert legacy in split.valid
    assert split.legacy_valid == 1
    assert 'legacy' in split.describe()


def test_bench_load_samples_strides_across_files(tmp_path):
    """Regression (I3): the bench sampled the first N rows in file order.

    With one file per board that drew 400 samples from 3-4 boards, silently
    shrinking the fixed 16-board consistency panel to 3-4 boards while the
    printed pair count still looked healthy.
    """
    data_dir = tmp_path / 'train_samples'
    data_dir.mkdir()
    for i in range(8):
        _write_raw(str(data_dir), f'b{i}', _BOARDS[i], rows=8)
    files = sorted(str(data_dir / f'turn_train_b{i}.raw.pt') for i in range(8))

    samples = abstraction_floor._load_samples(files, 8)

    assert len(samples) == 8
    boards = {card_tools.board_to_key(s[0]) for s in samples}
    assert len(boards) == 8, (
        f'8 samples spanned only {len(boards)} boards — a prefix of the first '
        f'file(s) would give 1')


def test_bench_load_samples_respects_the_limit(tmp_path):
    data_dir = tmp_path / 'train_samples'
    data_dir.mkdir()
    for i in range(4):
        _write_raw(str(data_dir), f'b{i}', _BOARDS[i], rows=10)
    files = sorted(str(data_dir / f'turn_train_b{i}.raw.pt') for i in range(4))

    assert len(abstraction_floor._load_samples(files, 6)) == 6
    assert len(abstraction_floor._load_samples(files, 100)) == 40
    assert abstraction_floor._load_samples([], 10) == []
