"""Measure the cost of count-mean vs range-weighted CFV bucketing.

For real raw turn samples, bucketize the targets two ways:
  - count-mean      (what bucketize_samples.py currently does)
  - range-weighted  (EV/zero-sum preserving)
and report:
  1. zero-sum residual  ⟨bt1,br1⟩+⟨bt2,br2⟩  for each (pot-fraction units)
  2. per-bucket target difference |bt_cm - bt_rw| over VALID buckets,
     vs typical |target|, plus the implied SmoothL1(diff) — the floor it
     puts under the Huber training loss.
"""
import os, sys, glob, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from deepstack.cards import card_tools
from deepstack import settings
from deepstack.buckets.bucket_conversion import BucketConversion

dev = torch.device('cpu')
settings.device = dev
HC = card_tools.HAND_COUNT
conv = BucketConversion()

files = sorted(glob.glob('data/train_samples/turn_train_gpu_s*_*.raw.pt'))
random.seed(0)
files = random.sample(files, min(8, len(files)))

zs_cm, zs_rw = [], []          # zero-sum residuals
diff_abs = []                  # |bt_cm - bt_rw| over valid buckets
tgt_abs = []                   # |bt_rw| over valid buckets (reference magnitude)
huber_floor = []               # SmoothL1(bt_cm - bt_rw) over valid buckets

N_PER_FILE = 40
for f in files:
    d = torch.load(f, map_location='cpu', weights_only=False)
    n = len(d['pot'])
    rows = random.sample(range(n), min(N_PER_FILE, n))
    for r in rows:
        board = d['board'][r].to(torch.long)
        pot = float(d['pot'][r])
        conv.set_board(board)
        RM = conv._range_matrix            # [HC, B] one-hot
        VM = conv._value_matrix            # [HC, B] = RM / counts
        cnt = conv._bucket_counts          # [B]
        mask = conv.get_possible_bucket_mask()  # [B] 1 if bucket has hands

        res_cm = 0.0
        res_rw = 0.0
        for p, (rk, ck) in enumerate([('p1_range','p1_cfv'), ('p2_range','p2_cfv')]):
            rng = d[rk][r].to(dev).float()          # sums to 1
            v = d[ck][r].to(dev).float() / pot      # per-hand value, pot-fraction
            br = rng @ RM                           # bucket range (sum)
            bt_cm = v @ VM                           # count-mean target
            num = (rng * v) @ RM                     # sum r*v into buckets
            br_safe = br.clamp(min=1e-12)
            bt_rw = num / br_safe                    # range-weighted target
            res_cm += float((bt_cm * br).sum())
            res_rw += float((bt_rw * br).sum())
            valid = mask > 0
            diff_abs.append((bt_cm - bt_rw).abs()[valid])
            tgt_abs.append(bt_rw.abs()[valid])
            huber_floor.append(F.smooth_l1_loss(bt_cm[valid], bt_rw[valid], reduction='none'))
        zs_cm.append(abs(res_cm))
        zs_rw.append(abs(res_rw))

zs_cm = torch.tensor(zs_cm); zs_rw = torch.tensor(zs_rw)
diff_abs = torch.cat(diff_abs); tgt_abs = torch.cat(tgt_abs); huber_floor = torch.cat(huber_floor)

print(f"samples measured: {len(zs_cm)}  (valid bucket entries: {len(diff_abs)})\n")
print("== zero-sum residual  ⟨bt1,br1⟩+⟨bt2,br2⟩  (pot-fraction; ideal=0) ==")
print(f"  count-mean      : mean {zs_cm.mean():.4f}  median {zs_cm.median():.4f}  p95 {zs_cm.quantile(0.95):.4f}  max {zs_cm.max():.4f}")
print(f"  range-weighted  : mean {zs_rw.mean():.6f}  max {zs_rw.max():.6f}   (should be ~0)\n")
print("== per-bucket target error |count_mean - range_weighted| (pot-fraction) ==")
print(f"  |bt_cm - bt_rw| : mean {diff_abs.mean():.4f}  median {diff_abs.median():.4f}  p95 {diff_abs.quantile(0.95):.4f}  max {diff_abs.max():.4f}")
print(f"  |target| (ref)  : mean {tgt_abs.mean():.4f}  median {tgt_abs.median():.4f}")
print(f"  relative error  : {float(diff_abs.mean()/tgt_abs.mean()*100):.1f}% of mean target magnitude\n")
print("== implied SmoothL1/Huber FLOOR from this mismatch ==")
print(f"  mean SmoothL1(cm vs rw) over valid buckets: {huber_floor.mean():.5f}")
print(f"  (compare: first turn net reached valid Huber ~0.083)")
