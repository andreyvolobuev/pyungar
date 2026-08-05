#!/usr/bin/env python3
"""Plot the training-log loss curve (ASCII always; PNG if matplotlib present).

  python plot_loss.py --street turn
Reads data/models/{street}_training_log.csv (epoch,train_loss,valid_loss,...).
The loss is bucket-level masked Huber. For context, the measured per-hand
within-bucket FLOOR is ~0.055 pot-frac RMSE (no net can beat the bucketing
below that).
"""
import argparse
import csv
import os


def ascii_chart(epochs, series, labels, height=16, width=70):
    ys = [v for s in series for v in s]
    lo, hi = min(ys), max(ys)
    if hi == lo:
        hi = lo + 1e-9
    n = len(epochs)
    step = max(1, n // width)
    cols = list(range(0, n, step))
    grid = [[' '] * len(cols) for _ in range(height)]
    marks = ['*', '+', 'o']
    for si, s in enumerate(series):
        for ci, i in enumerate(cols):
            row = int((hi - s[i]) / (hi - lo) * (height - 1))
            grid[row][ci] = marks[si % len(marks)]
    print(f"\n  loss  (y: {lo:.4f}..{hi:.4f},  x: epoch 1..{epochs[-1]})")
    for r, line in enumerate(grid):
        ytick = hi - (hi - lo) * r / (height - 1)
        print(f"  {ytick:7.4f} |{''.join(line)}")
    print(f"          +{'-' * len(cols)}")
    print("          " + "  ".join(f"{marks[i % len(marks)]}={labels[i]}"
                                   for i in range(len(series))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--street', default='turn')
    p.add_argument('--model-dir', default='data/models')
    p.add_argument('--floor', type=float, default=0.055,
                   help='measured per-hand within-bucket floor (pot-frac RMSE)')
    args = p.parse_args()

    path = os.path.join(args.model_dir, f'{args.street}_training_log.csv')
    if not os.path.exists(path):
        print(f"No log at {path} — train first.")
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print("empty log")
        return
    epochs = [int(r['epoch']) for r in rows]
    train = [float(r['train_loss']) for r in rows]
    valid = [float(r['valid_loss']) for r in rows]
    best = min(valid)
    best_ep = epochs[valid.index(best)]

    print(f"=== {args.street} training ({len(epochs)} epochs) ===")
    print(f"  final train loss : {train[-1]:.5f}")
    print(f"  final valid loss : {valid[-1]:.5f}")
    print(f"  BEST valid loss  : {best:.5f}  (epoch {best_ep})")
    print(f"  (masked-Huber, bucket-level. Per-hand bucketing floor ≈ {args.floor} pot-frac RMSE.)")
    ascii_chart(epochs, [train, valid], ['train', 'valid'])

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train, label='train')
        plt.plot(epochs, valid, label='valid')
        plt.xlabel('epoch'); plt.ylabel('masked Huber loss')
        plt.title(f'{args.street} value net — loss')
        plt.legend(); plt.grid(True, alpha=0.3)
        out = os.path.join(args.model_dir, f'{args.street}_loss.png')
        plt.savefig(out, dpi=110, bbox_inches='tight')
        print(f"\n  saved PNG: {out}")
    except Exception as e:
        print(f"\n  (no PNG — matplotlib unavailable: {type(e).__name__}. ASCII above.)")


if __name__ == '__main__':
    main()
