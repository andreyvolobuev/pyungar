#!/usr/bin/env python3
"""Count all generated raw samples in data/train_samples, broken down by street
and by source (laptop vs cloud). Uses mmap so only the 'pot' tensor metadata is
read, not the heavy range/CFV tensors."""
import glob
import os
import collections

import torch

files = sorted(glob.glob('data/train_samples/*.raw.pt'))
by_street_n = collections.Counter()
by_street_f = collections.Counter()
cloud_n = laptop_n = tot = bad = 0

for f in files:
    base = os.path.basename(f)
    street = base.split('_')[0]
    try:
        try:
            d = torch.load(f, map_location='cpu', mmap=True)
        except Exception:
            d = torch.load(f, map_location='cpu', weights_only=False)
        n = int(d['pot'].shape[0])
    except Exception:
        bad += 1
        continue
    tot += n
    by_street_n[street] += n
    by_street_f[street] += 1
    if 'gpu' in base or 'cloud' in base:
        cloud_n += n
    else:
        laptop_n += n

print(f"files scanned: {len(files)}   unreadable: {bad}")
print(f"TOTAL samples: {tot}")
for s in sorted(by_street_n):
    print(f"  {s:8s}: {by_street_n[s]:>8d}  ({by_street_f[s]} files)")
print(f"by source:  laptop={laptop_n}   cloud={cloud_n}")
