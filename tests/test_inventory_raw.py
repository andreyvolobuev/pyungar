"""Tests for the raw sample inventory script.

These tests verify that the board leakage detection logic works correctly,
as well as board counting and pot histogram binning across multiple files.

The fixtures use the layout the pipeline really produces: EVERY raw file is
``turn_train_<stem>.raw.pt`` (scripts/gen_turns_queue.py writes one per board)
and the validation split is the frozen basename list in data/turn_work/, which
deepstack/training/make_valid_split.py applies by renaming the bucketized
triples. There are no ``turn_valid_*.raw.pt`` files anywhere in the pipeline,
so leakage is produced the way it can really happen: a board whose stem is
held out that ALSO has a second-pass file (``<stem>_1.raw.pt``) whose stem is
not listed, putting the same board in both splits.
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch

# Add repo root to path so we can import scripts
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.inventory_raw import run_inventory


def _write_raw(directory, stem, boards, pots, street='turn'):
    """Write data/train_samples-style {street}_train_{stem}.raw.pt."""
    n = len(pots)
    payload = {
        'board': torch.tensor(boards, dtype=torch.long).reshape(n, -1),
        'pot': torch.tensor(pots, dtype=torch.float),
        'p1_range': torch.zeros(n, 1326, dtype=torch.float),
        'p2_range': torch.zeros(n, 1326, dtype=torch.float),
        'p1_cfv': torch.zeros(n, 1326, dtype=torch.float),
        'p2_cfv': torch.zeros(n, 1326, dtype=torch.float),
    }
    torch.save(payload, Path(directory) / f'{street}_train_{stem}.raw.pt')


def _freeze(list_dir, stems, street='turn'):
    """Write the frozen {street}_valid_basenames.txt the pipeline commits."""
    os.makedirs(list_dir, exist_ok=True)
    with open(Path(list_dir) / f'{street}_valid_basenames.txt', 'w') as handle:
        for stem in stems:
            handle.write(stem + '\n')


def _run(data_dir, list_dir, street='turn'):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        run_inventory(street, data_dir, list_dir=list_dir)
    return output.getvalue()


class TestInventoryRaw:
    """Test suite for inventory_raw report script."""

    def test_leakage_detection_single_board(self):
        """A held-out board that also has an unlisted second-pass file leaks.

        This is the critical test that proves the board intersection logic
        works, distinguishing a working implementation from one that
        unconditionally prints "clean" due to logic errors.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])
            _write_raw(data_dir, 'boardB', [[4, 5, 6, 7]], [200.0])
            # Second solving pass over boardB: same board, unlisted stem.
            _write_raw(data_dir, 'boardB_1', [[4, 5, 6, 7]], [300.0])
            _freeze(list_dir, ['boardB'])

            output_str = _run(data_dir, list_dir)

            assert 'LEAKAGE' in output_str, \
                'Leakage not detected when board appears in both splits'
            assert '1 boards appear in BOTH splits' in output_str, \
                'Leakage count not reported correctly'
            assert 'every reported validation loss is optimistic' in output_str

    def test_clean_split_disjoint_boards(self):
        """Clean split reported when train and valid share no board.

        This is the vacuous success case. Combined with
        test_leakage_detection_single_board, these two prove the intersection
        logic can fail and succeed respectively.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])
            _write_raw(data_dir, 'boardB', [[4, 5, 6, 7]], [200.0])
            _write_raw(data_dir, 'boardC', [[8, 9, 10, 11]], [150.0])
            _freeze(list_dir, ['boardC'])

            output_str = _run(data_dir, list_dir)

            assert 'board split is clean' in output_str, \
                'Clean split not reported when boards are disjoint'
            assert 'LEAKAGE' not in output_str, \
                'Leakage incorrectly reported for disjoint boards'

    def test_valid_split_comes_from_the_frozen_list_not_a_glob(self):
        """Regression (C1): there are no {street}_valid_*.raw.pt files.

        The whole corpus is written as {street}_train_*; a tool that resolved
        the validation split by globbing {street}_valid_*.raw.pt reported an
        EMPTY valid split on a perfectly good corpus. Here two of three files
        are held out by the frozen list, so a glob-based implementation would
        print '[valid] 0 samples' and this fails.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])
            _write_raw(data_dir, 'boardB', [[4, 5, 6, 7]], [200.0])
            _write_raw(data_dir, 'boardC', [[8, 9, 10, 11]], [150.0])
            _freeze(list_dir, ['boardB', 'boardC'])

            output_str = _run(data_dir, list_dir)

            assert '[train] 1 samples over 1 distinct boards' in output_str
            assert '[valid] 2 samples over 2 distinct boards' in output_str
            assert not list(data_dir.glob('turn_valid_*.raw.pt')), \
                'fixture must not invent valid raw files — the pipeline does not'

    def test_missing_frozen_list_says_so(self):
        """No frozen list -> everything is train, and the report says why."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])

            output_str = _run(data_dir, list_dir)

            assert 'no frozen valid list' in output_str
            assert '[valid] 0 samples' in output_str

    def test_listed_basenames_without_raw_files_are_counted(self):
        """A partially restored corpus must report, not hide, the shortfall."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])
            _freeze(list_dir, ['boardA', 'boardZ', 'boardY'])

            output_str = _run(data_dir, list_dir)

            assert '2 listed basename(s) have no raw file' in output_str

    def test_board_counting_across_files(self):
        """Distinct boards are counted correctly across multiple files.

        Verifies that boards are deduplicated when the same board appears in
        multiple files within the same split.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'chunk1', [[0, 1, 2, 3], [4, 5, 6, 7]],
                       [100.0, 200.0])
            _write_raw(data_dir, 'chunk2', [[4, 5, 6, 7], [8, 9, 10, 11]],
                       [300.0, 400.0])
            _freeze(list_dir, [])

            output_str = _run(data_dir, list_dir)

            # 4 sample rows, 3 distinct boards.
            assert '[train] 4 samples over 3 distinct boards' in output_str, \
                'Board deduplication across files not working correctly'

    def test_pot_distribution_binning(self):
        """Pot values are binned according to _POT_EDGES.

        Boundaries: [100, 200, 400, 2000, 6000, 19951].
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'chunk1',
                       [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                       [150.0, 300.0, 1000.0])
            _freeze(list_dir, [])

            output_str = _run(data_dir, list_dir)

            assert 'pot [  100,   200):' in output_str and '1' in output_str.split('pot [  100,   200):')[1].split('\n')[0]
            assert 'pot [  200,   400):' in output_str and '1' in output_str.split('pot [  200,   400):')[1].split('\n')[0]
            assert 'pot [  400,  2000):' in output_str and '1' in output_str.split('pot [  400,  2000):')[1].split('\n')[0]

    def test_multiple_leaked_boards(self):
        """Leakage detection with several boards in both splits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / 'train_samples'
            list_dir = Path(tmpdir) / 'work'
            data_dir.mkdir()

            _write_raw(data_dir, 'boardA', [[0, 1, 2, 3]], [100.0])
            _write_raw(data_dir, 'boardB', [[4, 5, 6, 7]], [200.0])
            _write_raw(data_dir, 'boardB_1', [[4, 5, 6, 7]], [250.0])
            _write_raw(data_dir, 'boardC', [[8, 9, 10, 11]], [300.0])
            _write_raw(data_dir, 'boardC_1', [[8, 9, 10, 11]], [350.0])
            _freeze(list_dir, ['boardB', 'boardC'])

            output_str = _run(data_dir, list_dir)

            assert 'LEAKAGE' in output_str
            assert '2 boards appear in BOTH splits' in output_str
