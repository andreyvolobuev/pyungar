"""Tests for the raw sample inventory script.

These tests verify that the board leakage detection logic works correctly,
as well as board counting and pot histogram binning across multiple files.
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


class TestInventoryRaw:
    """Test suite for inventory_raw report script."""

    def test_leakage_detection_single_board(self):
        """Test that board leakage is detected when one board appears in both splits.

        This is the critical test that proves the board intersection logic works,
        distinguishing a working implementation from one that unconditionally
        prints "clean" due to logic errors.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create train split with boards (0,1,2,3) and (4,5,6,7)
            train_file = Path(tmpdir) / "turn_train_1.raw.pt"
            board_train = torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long
            )
            pot_train = torch.tensor([100.0, 200.0], dtype=torch.float)
            range_train = torch.zeros(2, 1326, dtype=torch.float)
            cfv_train = torch.zeros(2, 1326, dtype=torch.float)

            train_data = {
                'board': board_train,
                'pot': pot_train,
                'p1_range': range_train,
                'p2_range': range_train,
                'p1_cfv': cfv_train,
                'p2_cfv': cfv_train,
            }
            torch.save(train_data, train_file)

            # Create valid split with boards (4,5,6,7) [leaked] and (8,9,10,11)
            valid_file = Path(tmpdir) / "turn_valid_1.raw.pt"
            board_valid = torch.tensor(
                [[4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.long
            )
            pot_valid = torch.tensor([150.0, 250.0], dtype=torch.float)

            valid_data = {
                'board': board_valid,
                'pot': pot_valid,
                'p1_range': range_train,
                'p2_range': range_train,
                'p1_cfv': cfv_train,
                'p2_cfv': cfv_train,
            }
            torch.save(valid_data, valid_file)

            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_inventory('turn', tmpdir)

            output_str = output.getvalue()

            # Verify leakage is detected
            assert 'LEAKAGE' in output_str, \
                'Leakage not detected when board appears in both splits'
            assert '1 boards appear in BOTH splits' in output_str, \
                'Leakage count not reported correctly'
            assert 'every reported validation loss is optimistic' in output_str

    def test_clean_split_disjoint_boards(self):
        """Test that clean split is reported when train and valid have no overlapping boards.

        This is the vacuous success case. Combined with test_leakage_detection_single_board,
        these two tests prove the intersection logic can fail and succeed respectively.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create train split with boards (0,1,2,3) and (4,5,6,7)
            train_file = Path(tmpdir) / "turn_train_1.raw.pt"
            board_train = torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long
            )
            pot_train = torch.tensor([100.0, 200.0], dtype=torch.float)
            range_train = torch.zeros(2, 1326, dtype=torch.float)
            cfv_train = torch.zeros(2, 1326, dtype=torch.float)

            train_data = {
                'board': board_train,
                'pot': pot_train,
                'p1_range': range_train,
                'p2_range': range_train,
                'p1_cfv': cfv_train,
                'p2_cfv': cfv_train,
            }
            torch.save(train_data, train_file)

            # Create valid split with disjoint boards (8,9,10,11) and (12,13,14,15)
            valid_file = Path(tmpdir) / "turn_valid_1.raw.pt"
            board_valid = torch.tensor(
                [[8, 9, 10, 11], [12, 13, 14, 15]], dtype=torch.long
            )
            pot_valid = torch.tensor([150.0, 250.0], dtype=torch.float)

            valid_data = {
                'board': board_valid,
                'pot': pot_valid,
                'p1_range': range_train,
                'p2_range': range_train,
                'p1_cfv': cfv_train,
                'p2_cfv': cfv_train,
            }
            torch.save(valid_data, valid_file)

            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_inventory('turn', tmpdir)

            output_str = output.getvalue()

            # Verify clean split is reported
            assert 'board split is clean' in output_str, \
                'Clean split not reported when boards are disjoint'
            assert 'LEAKAGE' not in output_str, \
                'Leakage incorrectly reported for disjoint boards'

    def test_board_counting_across_files(self):
        """Test that distinct boards are counted correctly across multiple files.

        Verifies that boards are deduplicated when the same board appears in
        multiple files within the same split.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create first train file with boards (0,1,2,3) and (4,5,6,7)
            train_file_1 = Path(tmpdir) / "turn_train_1.raw.pt"
            board_train_1 = torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long
            )
            pot_train_1 = torch.tensor([100.0, 200.0], dtype=torch.float)
            range_data = torch.zeros(2, 1326, dtype=torch.float)
            cfv_data = torch.zeros(2, 1326, dtype=torch.float)

            train_data_1 = {
                'board': board_train_1,
                'pot': pot_train_1,
                'p1_range': range_data,
                'p2_range': range_data,
                'p1_cfv': cfv_data,
                'p2_cfv': cfv_data,
            }
            torch.save(train_data_1, train_file_1)

            # Create second train file with boards (4,5,6,7) [repeat] and (8,9,10,11)
            train_file_2 = Path(tmpdir) / "turn_train_2.raw.pt"
            board_train_2 = torch.tensor(
                [[4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.long
            )
            pot_train_2 = torch.tensor([300.0, 400.0], dtype=torch.float)

            train_data_2 = {
                'board': board_train_2,
                'pot': pot_train_2,
                'p1_range': range_data,
                'p2_range': range_data,
                'p1_cfv': cfv_data,
                'p2_cfv': cfv_data,
            }
            torch.save(train_data_2, train_file_2)

            # Create empty valid split
            valid_file = Path(tmpdir) / "turn_valid_1.raw.pt"
            valid_data = {
                'board': torch.tensor([], dtype=torch.long).reshape(0, 4),
                'pot': torch.tensor([], dtype=torch.float),
                'p1_range': torch.zeros(0, 1326, dtype=torch.float),
                'p2_range': torch.zeros(0, 1326, dtype=torch.float),
                'p1_cfv': torch.zeros(0, 1326, dtype=torch.float),
                'p2_cfv': torch.zeros(0, 1326, dtype=torch.float),
            }
            torch.save(valid_data, valid_file)

            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_inventory('turn', tmpdir)

            output_str = output.getvalue()

            # Verify that train split shows 3 distinct boards (not 4, despite 4 board rows)
            # Boards: (0,1,2,3), (4,5,6,7), (8,9,10,11)
            assert '[train] 4 samples over 3 distinct boards' in output_str, \
                'Board deduplication across files not working correctly'

    def test_pot_distribution_binning(self):
        """Test that pot values are correctly binned according to _POT_EDGES.

        Verifies that the pot histogram correctly assigns values to bins based on
        the boundaries [100, 200, 400, 2000, 6000, 19951].
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create train file with specific pot values in each bin
            train_file = Path(tmpdir) / "turn_train_1.raw.pt"
            # Pot values: 150 (bin 0: [100,200)), 300 (bin 1: [200,400)), 1000 (bin 2: [400,2000))
            board_train = torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.long
            )
            pot_train = torch.tensor([150.0, 300.0, 1000.0], dtype=torch.float)
            range_data = torch.zeros(3, 1326, dtype=torch.float)
            cfv_data = torch.zeros(3, 1326, dtype=torch.float)

            train_data = {
                'board': board_train,
                'pot': pot_train,
                'p1_range': range_data,
                'p2_range': range_data,
                'p1_cfv': cfv_data,
                'p2_cfv': cfv_data,
            }
            torch.save(train_data, train_file)

            # Create empty valid split
            valid_file = Path(tmpdir) / "turn_valid_1.raw.pt"
            valid_data = {
                'board': torch.tensor([], dtype=torch.long).reshape(0, 4),
                'pot': torch.tensor([], dtype=torch.float),
                'p1_range': torch.zeros(0, 1326, dtype=torch.float),
                'p2_range': torch.zeros(0, 1326, dtype=torch.float),
                'p1_cfv': torch.zeros(0, 1326, dtype=torch.float),
                'p2_cfv': torch.zeros(0, 1326, dtype=torch.float),
            }
            torch.save(valid_data, valid_file)

            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_inventory('turn', tmpdir)

            output_str = output.getvalue()

            # Verify pot distribution is shown
            assert 'pot [  100,   200):' in output_str and '1' in output_str.split('pot [  100,   200):')[1].split('\n')[0]
            assert 'pot [  200,   400):' in output_str and '1' in output_str.split('pot [  200,   400):')[1].split('\n')[0]
            assert 'pot [  400,  2000):' in output_str and '1' in output_str.split('pot [  400,  2000):')[1].split('\n')[0]

    def test_multiple_leaked_boards(self):
        """Test leakage detection with multiple boards appearing in both splits."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create train split with boards (0,1,2,3), (4,5,6,7), (8,9,10,11)
            train_file = Path(tmpdir) / "turn_train_1.raw.pt"
            board_train = torch.tensor(
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], dtype=torch.long
            )
            pot_train = torch.tensor([100.0, 200.0, 300.0], dtype=torch.float)
            range_data = torch.zeros(3, 1326, dtype=torch.float)
            cfv_data = torch.zeros(3, 1326, dtype=torch.float)

            train_data = {
                'board': board_train,
                'pot': pot_train,
                'p1_range': range_data,
                'p2_range': range_data,
                'p1_cfv': cfv_data,
                'p2_cfv': cfv_data,
            }
            torch.save(train_data, train_file)

            # Create valid split with boards (4,5,6,7) [leaked] and (8,9,10,11) [leaked]
            valid_file = Path(tmpdir) / "turn_valid_1.raw.pt"
            board_valid = torch.tensor(
                [[4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=torch.long
            )
            pot_valid = torch.tensor([150.0, 250.0, 350.0], dtype=torch.float)

            valid_data = {
                'board': board_valid,
                'pot': pot_valid,
                'p1_range': range_data,
                'p2_range': range_data,
                'p1_cfv': cfv_data,
                'p2_cfv': cfv_data,
            }
            torch.save(valid_data, valid_file)

            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_inventory('turn', tmpdir)

            output_str = output.getvalue()

            # Verify that both leaked boards are detected
            assert 'LEAKAGE' in output_str
            assert '2 boards appear in BOTH splits' in output_str
