#!/usr/bin/env python3
"""Rank bucketing schemes on preserved raw samples — no training required.

Each scheme is fit (or reused) into its own scratch directory, then scored on
a held-out slice of raw samples. Reports the round-trip error a perfect
network could not avoid, plus how much of the bucket space each board reaches.

    PYTHONPATH=. venv/bin/python bench/abstraction_floor.py \
        --street turn --samples 400 --schemes baseline,canonical,k2000

Schemes:
    baseline      the centroids currently in data/buckets (no refit)
    canonical     k=1000 refit over all canonical boards instead of 200 random
    kNNNN         refit with k=NNNN over all canonical boards
    rank1000      every board populates all 1000 buckets (strength quantiles)
    balanced1000  every board populates all 1000 buckets (quota'd centroids)

The last two report a floor near zero BY CONSTRUCTION — roughly one hand per
bucket loses nothing in the round trip. Read their `consistency` column
alongside it: that is the axis they pay on, and a scheme has to be good on
both.
"""

import argparse
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.buckets import bucket_conversion
from deepstack.buckets import coverage_modes
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import iter_raw_files, resolve_raw_split
from deepstack.eval import abstraction

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}
_SCRATCH = 'data/cache/abstraction_bench'


def _load_samples(files, limit):
    """-> list of (board, ranges (2,1326), cfvs (2,1326), pot).

    STRIDES across files instead of reading a prefix of the first ones. The
    corpus is one file per board (scripts/gen_turns_queue.py), so taking the
    first `limit` rows in file order would draw 400 samples from 3-4 boards
    and silently shrink the fixed 16-board panel below to 3-4 boards — while
    still printing a healthy-looking pair count. Taking a few rows from each
    of many files makes the sample span as many boards as it has samples.
    """
    import torch
    if not files:
        return []
    per_file = max(1, -(-limit // len(files)))  # ceil
    out = []
    for _path, d in iter_raw_files(files):
        n = int(d['pot'].shape[0])
        for i in range(min(per_file, n)):
            board = d['board'][i].to(torch.long)
            ranges = torch.stack([d['p1_range'][i], d['p2_range'][i]]).to(
                settings.device, settings.dtype)
            cfvs = torch.stack([d['p1_cfv'][i], d['p2_cfv'][i]]).to(
                settings.device, settings.dtype)
            out.append((board, ranges, cfvs, float(d['pot'][i])))
            if len(out) >= limit:
                return out
    return out


_ORIGINAL_COMPUTE_BUCKETS = bucketer.compute_buckets


def _activate(scheme_dir, bucket_count, mode=None, street=None):
    """Point the whole bucketing stack at one scheme.

    Full-coverage modes are installed by swapping bucketer.compute_buckets,
    which is the single funnel every consumer (BucketConversion, the bench's
    own coverage call) goes through — so no production code needs a hook.
    """
    settings.bucket_directory = scheme_dir
    settings.bucket_count = bucket_count
    bucketer.BUCKET_COUNT = bucket_count
    bucketer.reset_centroid_cache()
    bucketer.reset_bucket_table_cache()
    # BucketConversion caches its matrices by (board_key, bucket_count) only,
    # NOT by scheme. Without this the second scheme silently reuses the
    # first's matrices and every scheme scores identically. Measured by
    # mutation (comment this line out and re-run Step 2b): the three
    # schemes' non-zero slot counts collapse from the correct 115/1000/1000
    # down to 115/115/115 — rank1000 and balanced1000 both silently reusing
    # baseline's matrices. That is why this line exists; it is not
    # redundant with reset_centroid_cache()/reset_bucket_table_cache()
    # above, which clear a different cache entirely.
    bucket_conversion._BUCKET_CONVERSION_CACHE.clear()

    if mode == 'rank':
        bucketer.compute_buckets = (
            lambda board: coverage_modes.rank_buckets(board, bucket_count))
    elif mode == 'balanced':
        centroids = bucketer.load_centroids(street)
        bucketer.compute_buckets = (
            lambda board: coverage_modes.balanced_buckets(
                board, bucket_count, centroids))
    else:
        bucketer.compute_buckets = _ORIGINAL_COMPUTE_BUCKETS


_FIXED_SCHEMES = ('baseline', 'rank1000', 'balanced1000', 'canonical')
_K_SCHEME_RE = re.compile(r'^k([0-9]+)$')


def _validate_scheme(scheme):
    """Raise SystemExit if `scheme` does not name a real scheme.

    Called on every requested scheme up front, in main(), before --clean
    touches the scratch directory, before samples are loaded, and before
    the per-scheme loop starts — not lazily as each scheme is reached by
    _prepare below. That laziness was the actual bug this closes:
    `k = 1000 if scheme == 'canonical' else int(scheme[1:])` never checked
    for the 'k' prefix, so 'j2000' silently became k=2000, 'K500' (wrong
    case) became k=500, and a bare '2000' (typo for 'k2000') became k=0 —
    accepted, scratch dir created, the full canonical-board featurization
    run (minutes), and only then a crash inside _kmeanspp_init (IndexError:
    index 0 is out of bounds for axis 0 with size 0). Validating everything
    before the loop also means a typo in the LAST scheme of a sweep is
    caught before the EARLIER ones pay for a fit, not after.
    """
    if scheme in _FIXED_SCHEMES:
        return
    m = _K_SCHEME_RE.match(scheme)
    if not m or int(m.group(1)) <= 0:
        raise SystemExit(
            f"Unrecognized scheme '{scheme}'. Accepted forms: "
            f"{', '.join(_FIXED_SCHEMES)}, or k<N> for a positive integer "
            f"N (e.g. k2000). Got a name that either lacks the literal "
            f"lowercase 'k' prefix or has a non-positive/non-numeric "
            f"suffix.")


def _prepare(scheme, street, street_name):
    """-> (scheme_dir, bucket_count, mode). Fits centroids if needed.

    Assumes `scheme` already passed `_validate_scheme` — main() validates
    every requested scheme before this is ever called, so the `int(...)`
    parse below cannot fail here.
    """
    if scheme == 'baseline':
        return 'data/buckets/', 1000, None
    if scheme == 'rank1000':
        return 'data/buckets/', 1000, 'rank'
    if scheme == 'balanced1000':
        return 'data/buckets/', 1000, 'balanced'

    scheme_dir = os.path.join(_SCRATCH, scheme) + os.sep
    k = 1000 if scheme == 'canonical' else int(scheme[1:])
    target = os.path.join(scheme_dir, f'{street_name}_centroids.npz')
    if os.path.exists(target):
        print(f'  reusing {target}')
        return scheme_dir, k, None

    os.makedirs(scheme_dir, exist_ok=True)
    _activate(scheme_dir, k)
    print(f'  fitting k={k} over all canonical {street_name} boards '
          f'(slow, one-off)...')
    bucketer.fit_global_buckets(street, k=k, all_canonical=True,
                                save=True, verbose=True)
    return scheme_dir, k, None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--samples', type=int, default=400)
    p.add_argument('--schemes',
                   default='baseline,rank1000,balanced1000,canonical,k2000,k4000')
    p.add_argument('--data-dir', default=settings.train_data_directory)
    p.add_argument('--list-dir', default=settings.valid_basenames_directory,
                   help='where the frozen {street}_valid_basenames.txt lives; '
                        'that list, not any filename, defines the held-out '
                        'split')
    p.add_argument('--clean', action='store_true',
                   help='Delete previously fitted scratch centroids first.')
    args = p.parse_args()

    street = _STREETS[args.street]
    schemes = [s.strip() for s in args.schemes.split(',') if s.strip()]
    # Validate ALL requested schemes before doing any work at all — before
    # --clean deletes anything, before samples are loaded, and before the
    # scheme loop below reaches even the first entry. See _validate_scheme
    # for why lazy, per-scheme validation is not good enough.
    for scheme in schemes:
        _validate_scheme(scheme)

    if args.clean and os.path.isdir(_SCRATCH):
        shutil.rmtree(_SCRATCH)

    # The held-out split is the frozen basename list applied to the
    # {street}_train_*.raw.pt files. Generation never writes
    # {street}_valid_*.raw.pt, so the old glob for them matched nothing on a
    # correctly restored corpus and this bench exited before scoring anything.
    split = resolve_raw_split(args.data_dir, args.street,
                              list_dir=args.list_dir)
    print(split.describe())
    samples = _load_samples(split.valid, args.samples)
    if not samples:
        raise SystemExit(
            f'No held-out raw samples resolved from {args.data_dir} '
            f'({split.describe()}). Restore them first; the bench scores '
            f'schemes against real solved situations.')
    boards_in_sample = len({card_tools.board_to_key(s[0]) for s in samples})
    print(f'scoring {len(samples)} held-out samples over '
          f'{boards_in_sample} distinct boards\n')

    original_dir = settings.bucket_directory
    original_k = settings.bucket_count
    rows = []
    try:
        for scheme in schemes:
            print(f'--- {scheme} ---')
            scheme_dir, k, mode = _prepare(scheme, street, args.street)
            _activate(scheme_dir, k, mode=mode, street=street)

            convs = {}
            mae = huber = 0.0
            distinct = max_per = 0.0
            boards_seen = []
            for board, ranges, cfvs, pot in samples:
                key = card_tools.board_to_key(board)
                conv = convs.get(key)
                if conv is None:
                    conv = BucketConversion(bucket_count=k)
                    conv.set_board(board)
                    convs[key] = conv
                    cov = abstraction.board_coverage(board, k)
                    boards_seen.append(board)
                    distinct += cov['distinct']
                    max_per += cov['max_hands_per_bucket']
                out = abstraction.sample_floor(conv, board, ranges, cfvs, pot)
                mae += out['mae']
                huber += out['huber']

            # A fixed 16-board panel, not the first N sample boards: the
            # consistency figure has to rest on the same evidentiary base for
            # every scheme, and 16 boards was measured to give the sparse
            # baseline enough qualifying pairs to mean something.
            panel = boards_seen[:16]
            cons = abstraction.cross_board_consistency(panel, k)
            possible = len(panel) * (len(panel) - 1) // 2

            n = len(samples)
            b = max(len(boards_seen), 1)
            rows.append((scheme, k, mae / n, huber / n, distinct / b,
                         max_per / b, cons['mean_pearson'],
                         cons['n_pairs'], possible))
    finally:
        _activate(original_dir, original_k)

    print(f'\n{"scheme":<14}{"k":>6}{"floor MAE":>11}{"floor Huber":>13}'
          f'{"buckets/board":>15}{"max hands/bkt":>15}{"consistency":>13}'
          f'{"pairs":>13}')
    for (scheme, k, mae, huber, distinct, max_per,
         consistency, n_pairs, possible) in rows:
        share = f'{n_pairs}/{possible}'
        low = ' *' if possible and n_pairs < 0.5 * possible else ''
        print(f'{scheme:<14}{k:>6}{mae:>11.4f}{huber:>13.5f}'
              f'{distinct:>15.0f}{max_per:>15.0f}{consistency:>13.3f}'
              f'{share:>13}{low}')
    print('\nfloor is in units of the pot, measured in CARD space; it is not '
          'comparable to the network validation loss (bucket space).')
    print('consistency is the mean cross-board Pearson of bucket -> mean hand '
          'strength. Full-coverage schemes score a near-zero floor by '
          'construction, so judge them on this column too — the value net '
          'has no board input and can only use a board-independent index.')
    print('pairs is how many board pairs shared enough buckets to be '
          'compared at all, out of the possible pairs. A row marked * cleared '
          'fewer than half, so its consistency rests on a much weaker base '
          'than a row that cleared all of them — measured on the current '
          'scheme, boards populate 46-98 of 1000 buckets and a typical pair '
          'shares only ~11. Read consistency and pairs together or not at '
          'all; a high correlation over 8 shared buckets is not the same '
          'claim as the same correlation over 1000.')


if __name__ == '__main__':
    main()
