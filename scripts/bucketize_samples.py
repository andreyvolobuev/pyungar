"""Turn RAW generated samples into trainable (input, target, mask) tensors.

Raw samples (board + card-level ranges/CFVs + pot) are the bucketing-agnostic
source of truth. This step projects them into bucket space using the fitted
global centroids — it is cheap and fully repeatable, so changing the bucketing
(re-fit centroids) never requires re-running the expensive CFR solve.

    # 1) fit centroids once
    python scripts/fit_buckets.py --street turn
    # 2) bucketize raw -> trainable tensors (train.py reads these)
    python scripts/bucketize_samples.py --street turn

Processes both the train and valid prefixes for the street.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.datagen.data_generation import bucketize_raw_prefix, count_existing_raw_samples

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}
_NAMES = {settings.FLOP: 'flop', settings.TURN: 'turn'}


def _default_workers() -> int:
    """6 on the laptop (M4 sweet spot — same as data-gen workers)."""
    return max(1, min(6, (os.cpu_count() or 1) - 2))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--data-dir', default=settings.train_data_directory)
    p.add_argument('--bucket-count', type=int, default=settings.bucket_count)
    p.add_argument('--bucket-scheme', default=settings.bucket_scheme,
                   choices=settings.bucket_schemes,
                   help='How hands are ASSIGNED to buckets (settings.'
                        'bucket_scheme). Inference must run under the SAME '
                        'scheme — set DEEPSTACK_BUCKET_SCHEME when playing.')
    p.add_argument('--force', action='store_true',
                   help='Re-bucketize even if .inputs.pt already exist.')
    p.add_argument('--workers', type=int, default=_default_workers(),
                   help='Parallel file workers (1 = legacy single-process). '
                        'Each file is independent — speedup is ~linear up to '
                        'physical cores (M4: 6 is the measured sweet spot).')
    args = p.parse_args()

    street = _STREETS[args.street]
    name = _NAMES[street]
    settings.bucket_scheme = args.bucket_scheme
    print(f'Device: {settings.device}  workers: {args.workers}')
    print(f'Bucket scheme: {settings.bucket_scheme} '
          f'(k={args.bucket_count})')
    if settings.bucket_scheme != 'global':
        # Nothing downstream can detect the mismatch: a network trained on
        # one assignment and queried under another returns well-formed,
        # meaningless numbers.
        print(f'  *** Data bucketized under scheme '
              f"'{settings.bucket_scheme}'. Every process that USES the "
              f'resulting network — play.py, the bot service, data '
              f'generation for the next street — must run with '
              f"DEEPSTACK_BUCKET_SCHEME={settings.bucket_scheme} or its "
              f'output is meaningless, with no error anywhere. ***')

    for split in ('train', 'valid'):
        prefix = os.path.join(args.data_dir, f'{name}_{split}')
        total = count_existing_raw_samples(prefix)
        if total == 0:
            print(f'\n[{split}] no raw samples at {prefix}_*.raw.pt — skipping')
            continue
        print(f'\n[{split}] bucketizing {total} raw samples '
              f'({prefix}_*.raw.pt)...')
        n = bucketize_raw_prefix(prefix, bucket_count=args.bucket_count,
                                 force=args.force, workers=args.workers)
        print(f'[{split}] done: {n} batch file(s) written.')


if __name__ == '__main__':
    main()
