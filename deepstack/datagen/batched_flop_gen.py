#!/usr/bin/env python3
"""Batched flop data generation (GPU). Depth-limited solves with the trained
turn network at the flop->turn boundary, batched_flop_solver.batched_flop_solve
doing N range-pairs per solve on a shared board. Writes raw samples
byte-compatible with scripts/bucketize_samples.py (same keys as turn raws;
CFVs in chips, pot-norm deferred to bucketize).

Sampling mirrors batched_gen.py: for each canonical flop, for each of the 5
paper pot intervals, draw SPI pots; each (interval, rep) solves N fresh
range-pairs at one pot -> N samples. Per-board setup (NextRoundValue init,
flop all-in terminal equity) is paid once per board and amortised over
5 * SPI * N samples.

Requires a trained turn network (data/models/turn_value_net.pt).

Run on the GPU box:
  DEEPSTACK_DEVICE=cuda venv/bin/python batched_flop_gen.py \
      --batch 64 --spi 2 --shard 0/2 --label fixed_s1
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
from deepstack.datagen.batched_flop_solver import batched_flop_solve
from deepstack.nets.next_round_value import NextRoundValue
from deepstack.datagen.data_generation import _POT_INTERVALS

HC = ct.HAND_COUNT
OUTDIR = 'data/train_samples'


def canonical_flops():
    """All suit-isomorphic canonical flop boards (1755), deterministic order.

    Same canonicalization as scripts/gen_turns_queue.py for turns: the
    minimum over the 24 suit permutations of the (rank, suit) multiset.
    """
    reps = set()
    for cards in itertools.combinations(range(settings.card_count), 3):
        rs = [(c // 4, c % 4) for c in cards]
        best = min(tuple(sorted((r, perm[s]) for (r, s) in rs))
                   for perm in itertools.permutations(range(4)))
        reps.add(best)
    return [ct.canonicalize_board(torch.tensor(
                sorted(r * 4 + s for (r, s) in rep), dtype=torch.long))
            for rep in sorted(reps)]


def free():
    if settings.device.type == 'mps' and hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()
    elif settings.device.type == 'cuda':
        torch.cuda.empty_cache()


def main():
    from deepstack.nets.value_nn import ValueNn

    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=64,
                    help='range-pairs solved together per (board, pot)')
    ap.add_argument('--spi', type=int, default=2, help='pots per interval')
    ap.add_argument('--shard', default='0/1', help='I/N: board idx%%N==I')
    ap.add_argument('--max-chunks', type=int, default=0, help='0 = all')
    ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--skip', type=int, default=None)
    ap.add_argument('--label', default=None,
                    help='filename tag, unique per machine (default s{shard_i})')
    args = ap.parse_args()

    shard_i, shard_n = (int(x) for x in args.shard.split('/'))
    boards_all = canonical_flops()
    boards = [b for i, b in enumerate(boards_all) if i % shard_n == shard_i]
    os.makedirs(OUTDIR, exist_ok=True)
    label = args.label if args.label else f's{shard_i}'
    prefix = os.path.join(OUTDIR, f'flop_train_gpu_{label}')
    N, spi = args.batch, args.spi

    print(f'device={settings.device} batch={N} spi={spi} shard={args.shard} '
          f'boards={len(boards)}')
    turn_nn = ValueNn(settings.TURN)

    def _cidx(p):
        s = p.rsplit('_c', 1)[-1].split('.')[0]
        return int(s) if s.isdigit() else -1
    gidx = max((_cidx(p) for p in glob.glob(f'{prefix}_c*.raw.pt')),
               default=-1) + 1

    t0 = time.perf_counter()
    n_samples = 0
    n_chunks = 0
    rg = RangeGenerator()
    # Infinite passes over the shard's boards; fresh ranges every pass.
    for board in itertools.cycle(boards):
        if args.max_chunks and n_chunks >= args.max_chunks:
            break
        ci = gidx
        gidx += 1
        outfile = f'{prefix}_c{ci:05d}.raw.pt'
        if os.path.exists(outfile):
            continue

        t_chunk = time.perf_counter()
        nrv = NextRoundValue(turn_nn, board)   # cached per board (LRU)
        rg.set_board(board)
        acc = {k: [] for k in ('board', 'p1_range', 'p2_range',
                               'p1_cfv', 'p2_cfv', 'pot')}
        for iv, (lo, hi) in enumerate(_POT_INTERVALS):
            for r in range(spi):
                pot = int(torch.randint(lo, hi, (1,)).item())
                rr = torch.zeros(2, N, HC, dtype=settings.dtype,
                                 device=settings.device)
                rg.generate_range(rr[0])
                rg.generate_range(rr[1])
                cfv = batched_flop_solve(
                    board, [rr[0, i] for i in range(N)],
                    [rr[1, i] for i in range(N)], pot, turn_nn,
                    iters=args.iters, skip=args.skip, nrv=nrv)  # [N,2,HC]
                for k in range(N):
                    acc['board'].append(board.to(torch.long).cpu())
                    acc['p1_range'].append(rr[0, k].to('cpu', settings.dtype))
                    acc['p2_range'].append(rr[1, k].to('cpu', settings.dtype))
                    acc['p1_cfv'].append(cfv[k, 0].to('cpu', settings.dtype))
                    acc['p2_cfv'].append(cfv[k, 1].to('cpu', settings.dtype))
                    acc['pot'].append(float(pot))
                free()
                print(f'  chunk {ci} [{ct.cards_to_string(board)}]: '
                      f'solve {iv * spi + r + 1}/{5 * spi} (pot={pot}) '
                      f'+{N} samples | {time.perf_counter() - t_chunk:.0f}s',
                      flush=True)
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
        print(f'chunk {ci}: +{len(acc["pot"])} samples -> '
              f'{os.path.basename(outfile)} | total {n_samples} '
              f'| {rate:.0f} samples/h', flush=True)

    print(f'done: {n_chunks} chunks, {n_samples} samples, '
          f'{time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
