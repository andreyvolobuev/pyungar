#!/usr/bin/env python3
"""Generate training data for the flop value network.

Flop situations use depth-limited solving: the lookahead extends through
flop betting, and the trained turn network evaluates at the flop→turn
street boundary.

Requires a trained turn network (data/models/turn_value_net.pt).

Usage:
    cd deepstack_nlhe
    source venv/bin/activate
    python scripts/generate_flop_data.py [--count N]
"""

import sys
import os
import argparse

# Parse --device before importing settings (which reads DEEPSTACK_DEVICE at import time)
if '--device' in sys.argv:
    _idx = sys.argv.index('--device')
    if _idx + 1 < len(sys.argv):
        os.environ['DEEPSTACK_DEVICE'] = sys.argv[_idx + 1]

# Pin BLAS threads to 1 before importing torch/numpy/native code (see
# scripts/generate_turn_data.py for the rationale).
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.nets.value_nn import ValueNn
from deepstack.datagen.data_generation import generate_train_and_valid, set_verbose


def main():
    parser = argparse.ArgumentParser(description='Generate flop training data')
    parser.add_argument('--count', type=int, default=settings.flop_data_count,
                        help=f'Total samples (default: {settings.flop_data_count})')
    parser.add_argument('--batch-board-size', type=int, default=20,
                        help='Samples per board (default: 20)')
    parser.add_argument('--regenerate-valid', action='store_true',
                        help='Force re-generation of validation data')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed per-sample logging')
    parser.add_argument('--workers', '-w', type=int, default=0,
                        help='Parallel CPU workers (default: 0 = auto = cpu_count - 2). '
                             'Use --workers 1 for single-process GPU mode.')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cpu, mps, cuda (default: auto)')
    parser.add_argument('--board', type=str, default=None,
                        help='Generate all samples on this exact flop board, '
                             'e.g. --board KdJsQs (or "Kd Js Qs"). All samples '
                             'go to train (no valid split).')
    args = parser.parse_args()

    print(f'Device: {settings.device}')
    set_verbose(args.verbose)

    fixed_board = None
    if args.board:
        from deepstack.cards import card_tools
        fixed_board = card_tools.string_to_board(args.board)
        expected = settings.board_cards_cumulative[settings.FLOP]
        if fixed_board.numel() != expected:
            parser.error(f'--board must specify {expected} cards for the flop, '
                         f'got {fixed_board.numel()}: {args.board!r}')
        print(f'Fixed board: [{card_tools.cards_to_string(fixed_board)}]')

    print('Loading trained turn network...')
    turn_nn = ValueNn(settings.TURN)

    generate_train_and_valid(
        street=settings.FLOP,
        total_count=args.count,
        data_dir=settings.train_data_directory,
        raw_nn=turn_nn,
        batch_board_size=args.batch_board_size,
        regenerate_valid=args.regenerate_valid,
        num_workers=args.workers,
        fixed_board=fixed_board,
    )


if __name__ == '__main__':
    main()

