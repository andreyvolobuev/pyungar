#!/usr/bin/env python3
"""Hold out a FROZEN subset of bucketized turn files as a validation set.

train.py needs separate {street}_train_*.{inputs,targets,mask}.pt and
{street}_valid_*.*; bucketize_samples.py only writes the train side. This
script moves the held-out file-triples to {street}_valid_*.

The held-out set is FROZEN in data/turn_work/{street}_valid_basenames.txt
(committed to the repo). On every run this script reads that list and holds
out exactly those basenames — so the valid set is IDENTICAL across machines
and across retrains at growing data sizes. This makes loss-vs-N points
apples-to-apples (otherwise reshuffling random seeds with a growing file
set picks different validation boards each time, drowning the true signal
in noise).

If the basenames file is MISSING, the script picks a random ~frac subset
(seed) and WRITES that list, locking it in. Commit the written file.

Run AFTER bucketize_samples.py, BEFORE train_turn_network.py:
  python make_valid_split.py --street turn

Idempotent: refuses to run if valid files already exist (delete them to
re-extract from the frozen list).

NOTE: this renaming is the ONLY thing that creates a {street}_valid_* file,
and it happens after bucketization — the RAW samples stay named
{street}_train_*. Anything that needs the held-out RAW samples must redo the
basename match; data_generation.resolve_raw_split is that shared helper (its
--list-dir default lives in settings.valid_basenames_directory; the literal
below is kept in sync by hand so this script stays runnable standalone).
"""
import argparse
import glob
import os
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--street', default='turn')
    p.add_argument('--frac', type=float, default=0.1,
                   help='used only when no frozen list exists yet (first ever run)')
    p.add_argument('--data-dir', default='data/train_samples')
    p.add_argument('--list-dir', default='data/turn_work',
                   help='where the frozen basenames list lives (tracked in repo)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    name = args.street
    exts = ('.inputs.pt', '.targets.pt', '.mask.pt')
    list_path = os.path.join(args.list_dir, f'{name}_valid_basenames.txt')

    existing = glob.glob(os.path.join(args.data_dir, f'{name}_valid_*.inputs.pt'))
    if existing:
        print(f"{len(existing)} {name}_valid_* already exist — skipping "
              f"(delete them to re-extract from {list_path}).")
        return

    train_inputs = sorted(glob.glob(os.path.join(args.data_dir, f'{name}_train_*.inputs.pt')))
    if not train_inputs:
        print(f"No {name}_train_*.inputs.pt in {args.data_dir} — "
              f"run bucketize_samples.py first.")
        return

    # Pick the held-out basenames: prefer the frozen list (REPRODUCIBLE);
    # fall back to random + freeze that pick for the future.
    if os.path.exists(list_path):
        with open(list_path) as fh:
            picked_basenames = {ln.strip() for ln in fh if ln.strip()}
        source = f'frozen list ({list_path}, {len(picked_basenames)} basenames)'
    else:
        rng = random.Random(args.seed)
        k = max(1, round(len(train_inputs) * args.frac))
        sampled = rng.sample(train_inputs, k)
        picked_basenames = {
            os.path.basename(p)[len(f'{name}_train_'):-len('.inputs.pt')]
            for p in sampled
        }
        os.makedirs(args.list_dir, exist_ok=True)
        with open(list_path, 'w') as fh:
            for b in sorted(picked_basenames):
                fh.write(b + '\n')
        source = (f'random pick (seed={args.seed}, frac={args.frac:.0%}) → '
                  f'WROTE new frozen list to {list_path} (commit it).')

    moved = skipped_no_train = skipped_already_valid = 0
    for basename_stem in picked_basenames:
        train_base = f'{name}_train_{basename_stem}'
        valid_base = f'{name}_valid_{basename_stem}'
        srcs = [os.path.join(args.data_dir, train_base + e) for e in exts]
        if not all(os.path.exists(s) for s in srcs):
            if all(os.path.exists(os.path.join(args.data_dir, valid_base + e)) for e in exts):
                skipped_already_valid += 1
            else:
                skipped_no_train += 1
            continue
        for e in exts:
            os.rename(os.path.join(args.data_dir, train_base + e),
                      os.path.join(args.data_dir, valid_base + e))
        moved += 1

    print(f"source: {source}")
    print(f"Held out {moved}/{len(picked_basenames)} listed file-triples as "
          f"{name}_valid_* (train = the rest).")
    if skipped_no_train:
        print(f"  skipped {skipped_no_train} (basename in frozen list but not in "
              f"current bucketized set — expected if raw not yet generated).")
    if skipped_already_valid:
        print(f"  skipped {skipped_already_valid} (already in valid).")


if __name__ == '__main__':
    main()
