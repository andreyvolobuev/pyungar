#!/usr/bin/env python3
"""Batched auxiliary (preflop) data generation (GPU).

Paper: aux targets are the flop network's counterfactual values enumerated
over all C(52,3) = 22,100 flops and averaged with the pair-conditional
chance weight 1/C(48,3). No CFR solve — one NextRoundValue evaluation per
sample. This script vectorises that over --batch samples per NN sweep
(NextRoundValue.get_value_batch handles [S, 2, HC] natively) and writes the
same .inputs/.targets/.mask triples as generate_aux_data_direct.

Two one-time costs are cached:
  - flop centroids (data/buckets/flop_centroids.npz) must exist:
        python scripts/fit_buckets.py --street flop
  - the preflop bucket table (bucket index + valid mask for all 22,100
    flops) takes hours to compute; it is persisted to
    data/buckets/preflop_nrv_cache.pt and reused on every restart.

Usage (GPU box):
  DEEPSTACK_DEVICE=cuda venv/bin/python batched_aux_gen.py \
      --count 1000000 --batch 16 --chunk 5000 --label fixed_s1

Validation set: run again with --out-prefix aux_valid_gpu (fresh random
samples; preflop has a single "board", so there is no board-level split).

Equivalence vs the single-sample reference: test_batched_aux_gen.py.
"""

import os
import sys
import glob
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.buckets import bucketer

HC = ct.HAND_COUNT
OUTDIR = 'data/train_samples'
NRV_CACHE = os.path.join(settings.bucket_directory, 'preflop_nrv_cache.pt')


def aux_batch(nrv, conv, ranges_batch: torch.Tensor, pots: torch.Tensor):
    """Compute aux training rows for a batch of samples.

    Args:
        nrv: NextRoundValue(flop_nn, empty board).
        conv: BucketConversion(aux_bucket_count) with empty board set.
        ranges_batch: [S, 2, HC] preflop ranges.
        pots: [S] per-player committed chips.

    Returns (inputs [S, 2*169+1], targets [S, 2*169], masks [S, 2*169]).
    Targets are pot-fraction CFVs (the reference convention — get_value
    output is never multiplied by pot for aux samples).
    """
    S = ranges_batch.shape[0]
    cfvs = nrv.get_value_batch(ranges_batch, pots)          # [S, 2, HC]

    in1 = conv.card_range_to_bucket_range(ranges_batch[:, 0])
    in2 = conv.card_range_to_bucket_range(ranges_batch[:, 1])
    t1 = conv.card_value_to_bucket_value(cfvs[:, 0], ranges_batch[:, 0])
    t2 = conv.card_value_to_bucket_value(cfvs[:, 1], ranges_batch[:, 1])

    inputs = torch.cat(
        [in1, in2, (pots / settings.stack).unsqueeze(1)], dim=1)
    targets = torch.cat([t1, t2], dim=1)
    masks = conv.get_possible_bucket_mask().repeat(2).unsqueeze(0) \
        .expand(S, -1).clone()
    return inputs, targets, masks


def _centroids_stamp():
    path = bucketer.centroids_path(settings.FLOP)
    st = os.stat(path)
    return (path, st.st_size, int(st.st_mtime))


def _table_worker(args):
    """Compute bucket assignments for a slice of flop boards (CPU worker)."""
    lo, boards, bucket_dir = args
    os.environ['DEEPSTACK_DEVICE'] = 'cpu'
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    import torch as _torch
    _torch.set_num_threads(1)
    from deepstack import settings as _settings
    _settings.bucket_directory = bucket_dir
    from deepstack.cards import card_tools as _ct
    from deepstack.buckets import bucketer as _bucketer

    n = boards.shape[0]
    idx = _torch.zeros(n, HC, dtype=_torch.int16)
    val = _torch.zeros(n, HC, dtype=_torch.bool)
    for j in range(n):
        b = _ct.canonicalize_board(boards[j])
        bk = _bucketer.compute_buckets(b).cpu()
        v = bk >= 0
        idx[j, v] = bk[v].to(_torch.int16)
        val[j] = v
    return lo, idx, val


def build_preflop_table(flops: torch.Tensor, workers: int = 1):
    """Bucket index + valid mask for every flop board: ([B,HC] i16, [B,HC] bool).

    workers > 1 parallelises over boards with a spawn pool (each worker is
    CPU-pinned; results are identical to the sequential path — global
    centroids make assignment deterministic).
    """
    B = flops.shape[0]
    if workers <= 1:
        _, idx, val = _table_worker((0, flops, settings.bucket_directory))
        return idx, val

    import multiprocessing as mp
    step = (B + workers * 4 - 1) // (workers * 4)
    jobs = [(lo, flops[lo:lo + step].clone(), settings.bucket_directory)
            for lo in range(0, B, step)]
    idx = torch.zeros(B, HC, dtype=torch.int16)
    val = torch.zeros(B, HC, dtype=torch.bool)
    t0 = time.time()
    done = 0
    with mp.get_context('spawn').Pool(workers) as pool:
        for lo, part_idx, part_val in pool.imap_unordered(_table_worker, jobs):
            idx[lo:lo + part_idx.shape[0]] = part_idx
            val[lo:lo + part_val.shape[0]] = part_val
            done += part_idx.shape[0]
            print(f'  bucket table {done}/{B} boards '
                  f'({(time.time()-t0)/60:.0f}m)', flush=True)
    return idx, val


def load_or_build_nrv(flop_nn, table_workers: int = 1):
    """NextRoundValue over all flops, with the bucket table disk-cached."""
    from deepstack.nets.next_round_value import NextRoundValue, _cache_put

    empty = torch.tensor([], dtype=torch.long)
    board_key = ct.board_to_key(ct.canonicalize_board(empty))

    def _inject(next_boards, bucket_idx_i16, valid_bool, weight):
        _cache_put(board_key, {
            'next_boards': next_boards,
            'board_count': int(next_boards.shape[0]),
            '_bucket_idx': bucket_idx_i16.to(torch.long).to(settings.device),
            '_valid_mask': valid_bool.to(settings.dtype).to(settings.device),
            '_weight': float(weight),
        })

    if os.path.exists(NRV_CACHE):
        blob = torch.load(NRV_CACHE, weights_only=True)
        if tuple(blob['centroids_stamp']) == tuple(_centroids_stamp()):
            print(f'preflop bucket table: loaded from {NRV_CACHE}')
            _inject(blob['next_boards'], blob['bucket_idx'],
                    blob['valid_mask'], blob['weight'])
            return NextRoundValue(flop_nn, empty)
        print('preflop bucket table: centroids changed, rebuilding...')

    flops = ct.get_next_round_boards(empty)
    print(f'preflop bucket table: building for {flops.shape[0]} flops '
          f'with {table_workers} workers (one-time; cached afterwards)...')
    t0 = time.time()
    idx, val = build_preflop_table(flops, workers=table_workers)
    weight = 1.0 / ct.compatible_board_count(0)
    torch.save({
        'centroids_stamp': list(_centroids_stamp()),
        'next_boards': flops.cpu(),
        'board_count': flops.shape[0],
        'bucket_idx': idx,
        'valid_mask': val,
        'weight': weight,
    }, NRV_CACHE)
    print(f'  built in {(time.time()-t0)/60:.0f}m -> {NRV_CACHE}')
    _inject(flops, idx, val, weight)
    return NextRoundValue(flop_nn, empty)


def main():
    from deepstack.nets.value_nn import ValueNn
    from deepstack.nets.next_round_value import NextRoundValue  # noqa: F401 (cache import)
    from deepstack.buckets.bucket_conversion import BucketConversion
    from deepstack.cards.range_generator import RangeGenerator
    from deepstack.datagen.data_generation import _sample_pot_sizes

    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=1_000_000)
    ap.add_argument('--batch', type=int, default=16,
                    help='samples per NN sweep (memory-bound: ~0.7GB each)')
    ap.add_argument('--chunk', type=int, default=5000,
                    help='samples per saved file triple')
    ap.add_argument('--label', default='s0')
    ap.add_argument('--out-prefix', default='aux_train_gpu',
                    help='aux_train_gpu | aux_valid_gpu')
    ap.add_argument('--table-workers', type=int, default=0,
                    help='CPU workers for the one-time bucket-table build '
                         '(0 = cpu_count - 2)')
    args = ap.parse_args()
    if args.table_workers <= 0:
        args.table_workers = max(1, (os.cpu_count() or 4) - 2)

    os.makedirs(OUTDIR, exist_ok=True)
    prefix = os.path.join(OUTDIR, f'{args.out_prefix}_{args.label}')

    def _cidx(p):
        s = p.rsplit('_c', 1)[-1].split('.')[0]
        return int(s) if s.isdigit() else -1
    gidx = max((_cidx(p) for p in glob.glob(f'{prefix}_c*.inputs.pt')),
               default=-1) + 1

    flop_nn = ValueNn(settings.FLOP)
    nrv = load_or_build_nrv(flop_nn, table_workers=args.table_workers)
    empty = torch.tensor([], dtype=torch.long)
    conv = BucketConversion(bucket_count=settings.aux_bucket_count)
    conv.set_board(empty)
    rg = RangeGenerator()
    rg.set_board(empty)

    bc = settings.aux_bucket_count
    print(f'device={settings.device} batch={args.batch} chunk={args.chunk} '
          f'label={args.label} resume_at_c{gidx:05d}')

    t0 = time.time()
    done = 0
    while done < args.count:
        n_chunk = min(args.chunk, args.count - done)
        ci, gidx = gidx, gidx + 1
        c_in = torch.zeros(n_chunk, 2 * bc + 1, dtype=settings.dtype)
        c_t = torch.zeros(n_chunk, 2 * bc, dtype=settings.dtype)
        c_m = torch.zeros(n_chunk, 2 * bc, dtype=settings.dtype)
        w = 0
        while w < n_chunk:
            S = min(args.batch, n_chunk - w)
            ranges = torch.zeros(2, S, HC, dtype=settings.dtype,
                                 device=settings.device)
            rg.generate_range(ranges[0])
            rg.generate_range(ranges[1])
            pots = _sample_pot_sizes(S).to(settings.device)
            inputs, targets, masks = aux_batch(
                nrv, conv, ranges.permute(1, 0, 2).contiguous(), pots)
            c_in[w:w + S] = inputs.cpu()
            c_t[w:w + S] = targets.cpu()
            c_m[w:w + S] = masks.cpu()
            w += S
        torch.save(c_in, f'{prefix}_c{ci:05d}.inputs.pt')
        torch.save(c_t, f'{prefix}_c{ci:05d}.targets.pt')
        torch.save(c_m, f'{prefix}_c{ci:05d}.mask.pt')
        done += n_chunk
        rate = done / (time.time() - t0) * 3600
        print(f'chunk c{ci:05d}: +{n_chunk} -> {done}/{args.count} '
              f'| {rate:.0f} samples/h', flush=True)

    print(f'done: {done} samples in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
