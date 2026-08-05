#!/usr/bin/env python3
"""Batched turn data generation (GPU). Solves BATCH boards at once per pot via
batched_solver.batched_solve, writing raw samples byte-compatible with
scripts/bucketize_samples.py (same RAW_KEYS, raw chips, pot-norm deferred).

Sampling: for each chunk of BATCH canonical turn boards, for each of the 5 pot
intervals, draw SPI pots; each (interval, rep) solves all BATCH boards at one
pot (shared tree topology) -> BATCH samples. Per board that's SPI samples in
every interval, matching the paper's balanced pot distribution.

Run on the GPU box:
  DEEPSTACK_DEVICE=cuda venv/bin/python batched_gen.py --batch 16 --spi 2 --shard 0/1
"""
import os
import sys
import time
import glob
import itertools
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.datagen.batched_solver import batched_solve
from deepstack.datagen.data_generation import _POT_INTERVALS

HC = ct.HAND_COUNT
TURN = settings.TURN
CANON = 'data/turn_work/canonical_turns.txt'
OUTDIR = 'data/train_samples'

# Big/shallow pots solve faster at a SMALLER batch; small/deep pots want the
# full batch (measured 2026-05-31, box CUDA: pot 18000 N=8 1136/h vs N=16 825/h;
# pot 300 N=16 315/h vs N=8 208/h). Threshold ~ half-stack; tune at deploy.
BIG_POT_THRESHOLD = 10000
BIG_POT_N = 8   # big/shallow pots are fastest at N=8 on both 4090 and 5090 (measured)


def batch_n_for_pot(pot, base_n):
    """Batch size (boards solved together) for a given pot.

    Big/shallow pots (>threshold) are fastest at a fixed small N=8 (measured on
    4090 AND 5090); small/deep pots want the full base_n (16 on 4090's 24GB,
    32 on 5090's 32GB). Absolute N=8 (not base//2) keeps 4090 behavior (16→8)
    while giving the 5090 its measured optimum (32→8, not 32→16)."""
    if pot > BIG_POT_THRESHOLD:
        return max(1, min(base_n, BIG_POT_N))
    return base_n


def solve_chunk_at_pot(cards, p1s, p2s, pot, base_n, iters=None, skip=None):
    """Solve all boards at one pot, sub-batching into batch_n_for_pot(pot, base_n)
    boards per GPU solve. Returns [n, 2, HC] in board order (grouping-invariant)."""
    nb = batch_n_for_pot(pot, base_n)
    parts = []
    for j in range(0, len(cards), nb):
        parts.append(batched_solve(cards[j:j + nb], p1s[j:j + nb], p2s[j:j + nb],
                                    pot, TURN, iters=iters, skip=skip))
    return torch.cat(parts, dim=0)


def free():
    if settings.device.type == 'mps' and hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()
    elif settings.device.type == 'cuda':
        torch.cuda.empty_cache()


def load_boards():
    with open(CANON) as f:
        return [ln.strip() for ln in f if ln.strip()]


def gen_ranges(board):
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(rr[p])
    return rr[0, 0].clone(), rr[1, 0].clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=16, help='boards solved together')
    ap.add_argument('--spi', type=int, default=2, help='samples per pot interval')
    ap.add_argument('--shard', default='0/1', help='I/N: this worker does board idx%%N==I')
    ap.add_argument('--max-chunks', type=int, default=0, help='0 = all')
    ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--skip', type=int, default=None, help='CFR skip iters (default settings)')
    ap.add_argument('--label', default=None, help='filename prefix tag (default s{shard_i}); '
                    'set a unique value per machine to avoid file collisions across boxes')
    args = ap.parse_args()

    shard_i, shard_n = (int(x) for x in args.shard.split('/'))
    boards_all = load_boards()
    boards = [b for i, b in enumerate(boards_all) if i % shard_n == shard_i]
    os.makedirs(OUTDIR, exist_ok=True)
    B, spi = args.batch, args.spi
    chunks = [boards[i:i + B] for i in range(0, len(boards), B)]
    label = args.label if args.label else f's{shard_i}'
    prefix = os.path.join(OUTDIR, f'turn_train_gpu_{label}')
    print(f"device={settings.device} batch={B} spi={spi} shard={args.shard} "
          f"boards={len(boards)} chunks={len(chunks)}")

    # Global monotonic chunk index: repeated PASSES over the boards never collide.
    # Each pass re-solves every board with FRESH random ranges -> new distinct
    # samples. One pass = boards*5*spi; we loop passes forever (until killed or
    # --max-chunks) to accumulate toward 1M+. Resume past any existing files.
    def _cidx(p):
        s = p.rsplit('_c', 1)[-1].split('.')[0]
        return int(s) if s.isdigit() else -1
    gidx = max((_cidx(p) for p in glob.glob(f'{prefix}_c*.raw.pt')), default=-1) + 1

    t0 = time.perf_counter()
    n_samples = 0
    n_chunks = 0
    for chunk in itertools.cycle(chunks):    # infinite passes, fresh ranges each pass
        if args.max_chunks and n_chunks >= args.max_chunks:
            break
        ci = gidx
        gidx += 1
        outfile = f'{prefix}_c{ci:05d}.raw.pt'
        if os.path.exists(outfile):
            continue
        cards = [ct.canonicalize_board(ct.string_to_board(b)) for b in chunk]
        n = len(cards)
        acc = {k: [] for k in ('board', 'p1_range', 'p2_range', 'p1_cfv', 'p2_cfv', 'pot')}
        t_chunk = time.perf_counter()
        for iv, (lo, hi) in enumerate(_POT_INTERVALS):
            for r in range(spi):
                pot = int(torch.randint(lo, hi, (1,)).item())
                p1s, p2s = [], []
                for c in cards:
                    a, b = gen_ranges(c)
                    p1s.append(a)
                    p2s.append(b)
                cfv = solve_chunk_at_pot(cards, p1s, p2s, pot, n,
                                         iters=args.iters, skip=args.skip)  # [n,2,HC]
                for k in range(n):
                    acc['board'].append(cards[k].to(torch.long).cpu())
                    acc['p1_range'].append(p1s[k].to('cpu', settings.dtype))
                    acc['p2_range'].append(p2s[k].to('cpu', settings.dtype))
                    acc['p1_cfv'].append(cfv[k, 0].to('cpu', settings.dtype))
                    acc['p2_cfv'].append(cfv[k, 1].to('cpu', settings.dtype))
                    acc['pot'].append(float(pot))
                free()
                print(f'  chunk {ci}: solve {iv * spi + r + 1}/{5 * spi} '
                      f'(pot={pot}, interval {iv + 1}/5) +{n} samples | '
                      f'{time.perf_counter() - t_chunk:.0f}s', flush=True)
        out = {
            'board': torch.stack(acc['board']),
            'p1_range': torch.stack(acc['p1_range']),
            'p2_range': torch.stack(acc['p2_range']),
            'p1_cfv': torch.stack(acc['p1_cfv']),
            'p2_cfv': torch.stack(acc['p2_cfv']),
            'pot': torch.tensor(acc['pot'], dtype=settings.dtype),
        }
        torch.save(out, outfile)
        n_samples += len(acc['pot'])
        n_chunks += 1
        rate = n_samples / (time.perf_counter() - t0) * 3600
        print(f'chunk {ci}: +{len(acc["pot"])} samples -> {os.path.basename(outfile)} '
              f'| total {n_samples} | {rate:.0f} samples/h', flush=True)

    print(f'done: {n_chunks} chunks, {n_samples} samples, '
          f'{time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
