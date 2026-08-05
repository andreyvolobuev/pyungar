#!/usr/bin/env python3
"""Read-only inventory of the raw CFR samples.

Answers the questions the improvement plan depends on: how many samples
actually exist, how many distinct boards they cover, whether the pot
intervals are covered evenly, whether any board appears in BOTH the train and
valid split (which would make every reported validation loss optimistic), and
what the current bucket centroids were fit with.

The split is resolved the way the pipeline really produces it — every raw file
is written as ``{street}_train_*.raw.pt`` and the validation set is the frozen
basename list in data/turn_work/ — via
``data_generation.resolve_raw_split``; there are no ``{street}_valid_*.raw.pt``
files to glob.

    PYTHONPATH=. venv/bin/python scripts/inventory_raw.py --street turn
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.datagen.data_generation import iter_raw_files, resolve_raw_split

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}
_POT_EDGES = [100, 200, 400, 2000, 6000, 19951]


def _scan(files):
    """-> (n_samples, board_keys set, pot Counter over _POT_EDGES bins)."""
    n = 0
    boards = set()
    pots = Counter()
    for _path, d in iter_raw_files(files):
        n += int(d['pot'].shape[0])
        for row in d['board']:
            boards.add(tuple(int(c) for c in row.tolist()))
        for p in d['pot'].tolist():
            idx = int(np.searchsorted(_POT_EDGES, p, side='right')) - 1
            pots[max(0, min(idx, len(_POT_EDGES) - 2))] += 1
    return n, boards, pots


def run_inventory(street_name, data_dir, list_dir=None):
    """Run inventory for a given street and data directory.

    Args:
        street_name: 'turn' or 'flop'
        data_dir: path to the data directory containing raw sample files
        list_dir: directory holding the frozen {street}_valid_basenames.txt
            (defaults to settings.valid_basenames_directory)
    """
    if street_name not in _STREETS:
        raise ValueError(f"Unknown street: {street_name}")

    street = _STREETS[street_name]
    print(f'=== raw inventory: {street_name} ===')

    split_files = resolve_raw_split(data_dir, street_name, list_dir=list_dir)
    print(split_files.describe())

    splits = {}
    for split, files in (('train', split_files.train),
                         ('valid', split_files.valid)):
        n, boards, pots = _scan(files)
        splits[split] = (n, boards)
        print(f'\n[{split}] {n} samples over {len(boards)} distinct boards')
        if n:
            for i in range(len(_POT_EDGES) - 1):
                lo, hi = _POT_EDGES[i], _POT_EDGES[i + 1]
                print(f'    pot [{lo:5d}, {hi:5d}): {pots[i]:8d} '
                      f'({100.0 * pots[i] / n:5.1f} %)')

    overlap = splits['train'][1] & splits['valid'][1]
    total = splits['train'][0] + splits['valid'][0]
    print(f'\ntotal samples: {total}')
    if overlap:
        print(f'*** LEAKAGE: {len(overlap)} boards appear in BOTH splits; '
              f'every reported validation loss is optimistic ***')
    else:
        print('board split is clean: no board appears in both splits')

    path = bucketer.centroids_path(street)
    if os.path.exists(path):
        d = np.load(path)
        print(f'\ncentroids {path}')
        print(f'    shape={d["centroids"].shape} k={int(d["k"][0])} '
              f'n_bins={int(d["n_bins"][0])} seed={int(d["seed"][0])}')
        print('    NOTE: the fit board set is not recorded in the file. If '
              'these were fit with the default --n-boards 200 random boards '
              'rather than --all-canonical, refitting is a cheap first '
              'candidate scheme.')
    else:
        print(f'\nno centroids at {path}')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--data-dir', default=settings.train_data_directory)
    p.add_argument('--list-dir', default=settings.valid_basenames_directory,
                   help='where the frozen {street}_valid_basenames.txt lives')
    args = p.parse_args()

    run_inventory(args.street, args.data_dir, list_dir=args.list_dir)


if __name__ == '__main__':
    main()
