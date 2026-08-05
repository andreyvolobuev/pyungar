#!/usr/bin/env python3
"""Generate training data for the auxiliary (preflop) value network.

The auxiliary network approximates the expected output of the flop network
averaged over all C(52,3)=22100 possible flops.  Targets are computed by
directly calling NextRoundValue (no CFR solve), per the DeepStack supplement.

This is the LAST step in the bottom-up data generation pipeline:
    1. Turn data (solve through river, no NN)
    2. Flop data (uses trained turn NN)
    3. Auxiliary/preflop data (uses trained flop NN)  <- this script

Requires a trained flop network (data/models/flop_value_net.pt).

Usage:
    cd deepstack_nlhe
    source venv/bin/activate
    python scripts/generate_aux_data.py [--count N]
"""

import sys
import os
import glob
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
from deepstack.datagen.data_generation import (generate_aux_data_direct, count_existing_samples,
                             set_verbose)


def main():
    parser = argparse.ArgumentParser(
        description='Generate auxiliary (preflop) training data')
    parser.add_argument('--count', type=int, default=settings.aux_data_count,
                        help=f'Total samples (default: {settings.aux_data_count})')
    parser.add_argument('--regenerate-valid', action='store_true',
                        help='Force re-generation of validation data')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed per-sample logging')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cpu, mps, cuda (default: auto)')
    args = parser.parse_args()

    print(f'Device: {settings.device}')
    set_verbose(args.verbose)

    print('Loading trained flop network...')
    flop_nn = ValueNn(settings.FLOP)

    data_dir = settings.train_data_directory
    os.makedirs(data_dir, exist_ok=True)

    MAX_VALID_COUNT = 500
    valid_count = max(int(args.count * settings.valid_ratio), 1)
    valid_count = min(valid_count, MAX_VALID_COUNT)
    train_count = args.count - valid_count

    valid_prefix = os.path.join(data_dir, 'preflop_valid')
    train_prefix = os.path.join(data_dir, 'preflop_train')

    valid_exists = len(glob.glob(valid_prefix + '_*.inputs.pt')) > 0
    if valid_exists and not args.regenerate_valid:
        existing = count_existing_samples(valid_prefix)
        print(f'\n--- Validation data already exists ({existing} samples), skipping ---')
        print(f'    (use --regenerate-valid to regenerate)')
    else:
        print(f'\n--- Generating validation data ({valid_count} samples, direct avg) ---')
        generate_aux_data_direct(valid_count, valid_prefix, flop_nn)

    print(f'\n--- Generating training data ({train_count} samples, direct avg) ---')
    generate_aux_data_direct(train_count, train_prefix, flop_nn)


if __name__ == '__main__':
    main()
