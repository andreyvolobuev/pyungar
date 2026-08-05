#!/usr/bin/env python3
"""Generate training data for the turn value network.

Turn situations are solved exactly through the river — no depth-limited NN
is needed at the turn→river boundary (paper: "we did not use a neural
network after the final river card, but instead solved to the end of
the game").

Usage:
    cd deepstack_nlhe
    source venv/bin/activate
    python scripts/generate_turn_data.py [--count N]
"""

import sys
import os
import argparse

# Parse --device before importing settings (which reads DEEPSTACK_DEVICE at import time)
if '--device' in sys.argv:
    _idx = sys.argv.index('--device')
    if _idx + 1 < len(sys.argv):
        os.environ['DEEPSTACK_DEVICE'] = sys.argv[_idx + 1]

# Pin BLAS threads to 1 before importing torch/numpy/native code.  With
# multi-worker data generation each worker runs its own C CFR solver; without
# these vars Apple Accelerate / OpenBLAS spawn extra threads inside each
# worker, causing massive oversubscription on the M-series 16-core CPU
# and making N workers ~N× slower than expected.
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.datagen.data_generation import generate_train_and_valid, set_verbose


def main():
    parser = argparse.ArgumentParser(description='Generate turn training data')
    parser.add_argument('--count', type=int, default=settings.turn_data_count,
                        help=f'Total samples (default: {settings.turn_data_count})')
    parser.add_argument('--batch-board-size', type=int, default=1,
                        help='Samples per board (default: 1; keep at 1 to avoid forced board reuse)')
    parser.add_argument('--board-sampling', choices=['random', 'stratified'],
                        default=settings.turn_board_sampling,
                        help=f'Turn-board sampling mode (default: {settings.turn_board_sampling})')
    parser.add_argument('--no-board-shuffle', action='store_true',
                        help='In stratified mode, iterate boards in fixed order instead of shuffling each cycle')
    parser.add_argument('--regenerate-valid', action='store_true',
                        help='Force re-generation of validation data')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed per-sample logging')
    parser.add_argument('--workers', '-w', type=int, default=0,
                        help='Parallel CPU workers (default: 0 = auto = cpu_count - 2). '
                             'Benchmarks show 8 workers optimal on M4 Max; use 1 for GPU mode.')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cpu, mps, cuda (default: auto)')
    parser.add_argument('--use-native', dest='use_native',
                        action=argparse.BooleanOptionalAction, default=True,
                        help='Use C extension for CFR solver (default: True; pass --no-use-native to disable)')
    parser.add_argument('--save-interval', type=int, default=50,
                        help='Save every N samples to prevent data loss (default: 50, 0=disabled)')
    parser.add_argument('--min-pot', type=int, default=0,
                        help='Minimum pot size (0=no limit). Large pots → small trees → less RAM')
    parser.add_argument('--max-pot', type=int, default=0,
                        help='Maximum pot size (0=no limit). Small pots → large trees → more RAM')
    parser.add_argument('--board', type=str, default=None,
                        help='Generate all samples on this exact turn board, '
                             'e.g. --board KdJsQsAc (or "Kd Js Qs Ac"). All '
                             'samples go to train (no valid split).')
    parser.add_argument('--pot-mode', choices=['paper', 'stratified'],
                        default='paper',
                        help="Pot sampling: 'paper' = 5-interval distribution; "
                             "'stratified' = evenly cover [min-pot or 1, max-pot "
                             "or 20000] across --count samples (one random pot "
                             "per equal bin).")
    args = parser.parse_args()

    print(f'Device: {settings.device}')
    set_verbose(args.verbose)

    fixed_board = None
    if args.board:
        from deepstack.cards import card_tools
        fixed_board = card_tools.string_to_board(args.board)
        expected = settings.board_cards_cumulative[settings.TURN]
        if fixed_board.numel() != expected:
            parser.error(f'--board must specify {expected} cards for the turn, '
                         f'got {fixed_board.numel()}: {args.board!r}')
        print(f'Fixed board: [{card_tools.cards_to_string(fixed_board)}]')

    if args.use_native:
        try:
            from deepstack.native.cfr_bridge import solve_native  # noqa: F401
            print('Using native C CFR solver')
        except ImportError as e:
            print(f'Warning: C extension not available ({e}), falling back to Python')
            args.use_native = False

    if args.min_pot or args.max_pot:
        lo = args.min_pot or 100
        hi = args.max_pot or 19950
        print(f'Pot range: [{lo}, {hi}]')

    generate_train_and_valid(
        street=settings.TURN,
        total_count=args.count,
        data_dir=settings.train_data_directory,
        raw_nn=None,
        batch_board_size=args.batch_board_size,
        regenerate_valid=args.regenerate_valid,
        num_workers=args.workers,
        board_sampling=args.board_sampling,
        shuffle_boards=not args.no_board_shuffle,
        force_hand_level=True,
        use_native=args.use_native,
        save_interval=args.save_interval,
        min_pot=args.min_pot,
        max_pot=args.max_pot,
        fixed_board=fixed_board,
        pot_mode=args.pot_mode,
    )


if __name__ == '__main__':
    main()

