#!/usr/bin/env python3
"""Measure the irreducible WITHIN-BUCKET floor of our turn bucketing.

Our value net has no board input: it can at best output, per bucket, the
range-weighted mean CFV of that bucket. So the best per-hand accuracy ANY net
could reach (with this bucketing, even with infinite data) is bounded by the
variation of true per-hand CFVs *within* each bucket.

This replaces each hand's true CFV by its bucket's range-weighted mean and
measures the leftover error, in pot-fraction units. Answers: "is our 1000-bucket
clustering the bottleneck, or is it data/net quality?"

Run from repo root:  python _bucket_floor.py [N]
"""
import sys
import glob

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

HC = card_tools.HAND_COUNT
B = bucketer.get_bucket_count()
DATA = 'data/train_samples'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

files = sorted(glob.glob(DATA + '/turn_train_*.raw.pt'))
assert files, f"no turn samples in {DATA}"
print(f"buckets={B}  testing up to N={N} turn situations")

res, true, wgt = [], [], []   # per-hand residual, true cfv/pot, range weight (valid hands)
count = 0
for f in files:
    if count >= N:
        break
    d = torch.load(f, map_location='cpu')
    n = int(d['pot'].numel())
    for i in range(n):
        if count >= N:
            break
        board = d['board'][i].long()
        pot = float(d['pot'][i])
        if pot <= 0:
            continue
        bidx = bucketer.compute_buckets(board)        # [1326], -1 for invalid
        for rk, ck in (('p1_range', 'p1_cfv'), ('p2_range', 'p2_cfv')):
            rng = d[rk][i].float()
            cfv = d[ck][i].float() / pot              # pot-fraction
            valid = (bidx >= 0) & (rng > 0)
            if int(valid.sum()) == 0:
                continue
            bi = bidx.clamp_min(0)
            num = torch.zeros(B); den = torch.zeros(B)
            num.index_add_(0, bi[valid], (rng * cfv)[valid])
            den.index_add_(0, bi[valid], rng[valid])
            mean_b = num / den.clamp_min(1e-12)       # range-weighted bucket mean
            pred = mean_b[bi]                         # best board-blind per-hand output
            res.append(pred[valid] - cfv[valid])
            true.append(cfv[valid])
            wgt.append(rng[valid])
        count += 1

R = torch.cat(res); T = torch.cat(true); W = torch.cat(wgt)
W = W / W.sum()
wmean_t = (W * T).sum()
wvar_t = (W * (T - wmean_t) ** 2).sum()
wmse = (W * R ** 2).sum()
r2 = 1 - wmse / wvar_t
huber = torch.nn.functional.smooth_l1_loss(R, torch.zeros_like(R))

print(f"\nWITHIN-BUCKET FLOOR | {count} situations, {R.numel()} valid hands, {B} buckets")
print(f"  range-weighted RMSE = {float(wmse.sqrt()):.4f} pot-frac")
print(f"  R^2 (variance explained by bucket-mean) = {float(r2):.4f}  "
      f"-> bucketing captures {100*float(r2):.2f}% of per-hand CFV variation")
print(f"  unweighted RMSE = {float((R**2).mean().sqrt()):.4f}  MAE = {float(R.abs().mean()):.4f}  "
      f"per-hand Huber = {float(huber):.4f}")
print(f"  CFV spread: weighted std(true) = {float(wvar_t.sqrt()):.4f} pot-frac")
print(f"\n  => even a PERFECT bucketed net leaves ~{float(wmse.sqrt()):.3f} pot-frac "
      f"per-hand error from THIS bucketing alone.")
