"""Fit and persist the GLOBAL bucket centroids for a street.

Run this ONCE before generating/bucketizing data. The centroids are the
bucketing model: a single fixed clustering applied to every board, so bucket
index `b` means the same strategic cluster everywhere (the property the value
network needs, since the board is not a network input).

    python scripts/fit_buckets.py --street turn
    python scripts/fit_buckets.py --street flop --n-boards 300

Centroids are saved under settings.bucket_directory (data/buckets/).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.buckets import bucketer

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--all-canonical', action='store_true',
                   help='Enumerate EVERY suit-isomorphism board class instead of '
                        'random sampling (1755 flops / ~16k turns). Guarantees '
                        '100%% board coverage; ignores --n-boards.')
    p.add_argument('--n-boards', type=int, default=200,
                   help='Number of random boards to pool features from '
                        '(ignored when --all-canonical is set).')
    p.add_argument('--max-fit-points', type=int, default=80000,
                   help='Cap on pooled feature vectors fed to k-means.')
    p.add_argument('--k', type=int, default=settings.bucket_count,
                   help='Number of clusters (must match settings.bucket_count).')
    p.add_argument('--max-iters', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--force', action='store_true',
                   help='Overwrite existing centroids without prompting.')
    args = p.parse_args()

    street = _STREETS[args.street]
    path = bucketer.centroids_path(street)
    if os.path.exists(path) and not args.force:
        print(f'Centroids already exist at {path}. Use --force to overwrite.')
        return

    print(f'Device: {settings.device}')
    board_desc = 'ALL canonical boards' if args.all_canonical \
        else f'n_boards={args.n_boards}'
    print(f'Fitting {args.street} centroids ({board_desc}, '
          f'k={args.k}, max_fit_points={args.max_fit_points})...')
    centroids = bucketer.fit_global_buckets(
        street, n_boards=args.n_boards, max_fit_points=args.max_fit_points,
        k=args.k, max_iters=args.max_iters, seed=args.seed, save=True,
        all_canonical=args.all_canonical)
    print(f'Done. centroids shape={centroids.shape} -> {path}')


if __name__ == '__main__':
    main()
