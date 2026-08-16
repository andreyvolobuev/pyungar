#!/usr/bin/env python3
"""Card-space error of trained value nets on the frozen held-out raw samples.

The number the solver actually sees: |net prediction - true CFV| in units of
the pot, measured in CARD space after the bucket round trip. This is the
harness that produced the scheme-comparison table in RETRAIN_STATUS.md
(rebuilt after the original ad-hoc script was lost with a /tmp cleanup);
floor + net error there was reported additively, so both terms are printed
alongside the direct total.

    PYTHONPATH=. DEEPSTACK_DEVICE=cpu venv/bin/python bench/net_error.py \
        --street turn --samples 400 \
        --config old:data/models/turn_value_net.pt:global:1000 \
        --config full:data/models/turn_global_full_best.pt:global:1000 \
        --config pb300abs:data/models/turn_pb300abs_best.pt:perboard:300

Each --config is label:checkpoint:scheme:bucket_count. The scheme/k are
activated exactly the way training activated them; feeding a checkpoint the
wrong scheme produces well-formed nonsense, so the perboard/rank tables must
exist and match k (checked up front).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.buckets import bucket_conversion
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import iter_raw_files, resolve_raw_split
from deepstack.nets import net_builder

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}


def _load_samples(files, limit):
    """Same striding as bench/abstraction_floor.py: a few rows from each of
    many files, so the sample spans as many boards as it has samples."""
    if not files:
        return []
    per_file = max(1, -(-limit // len(files)))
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


def _activate(scheme: str, k: int):
    settings.bucket_scheme = scheme
    settings.bucket_count = k
    bucketer.BUCKET_COUNT = k
    bucketer.reset_centroid_cache()
    bucketer.reset_bucket_table_cache()
    # BucketConversion caches by (board_key, bucket_count) only, not by
    # scheme — same trap as documented in bench/abstraction_floor.py.
    bucket_conversion._BUCKET_CONVERSION_CACHE.clear()


def _check_table(street: int, scheme: str, k: int):
    """Non-global schemes need their own persisted table; verify it matches k.

    Without the table the per-board fallback recomputes k-means per board
    (minutes x 105 boards); with a table built for a different k the labels
    are silently out of range or wrongly scaled. Either way: stop early.
    """
    if scheme == 'global':
        return
    path = bucketer.bucket_table_path(street, scheme)
    if not os.path.exists(path):
        raise SystemExit(f'{scheme} needs its bucket table at {path}')
    d = torch.load(path, weights_only=True)
    max_label = int(d['buckets'].max())
    if max_label >= k:
        raise SystemExit(
            f'{path} holds labels up to {max_label}, incompatible with '
            f'k={k} — it was built for a different bucket count.')


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--samples', type=int, default=400)
    p.add_argument('--config', action='append', required=True,
                   help='label:checkpoint:scheme:bucket_count (repeatable)')
    p.add_argument('--data-dir', default=settings.train_data_directory)
    p.add_argument('--list-dir', default=settings.valid_basenames_directory)
    p.add_argument('--all-files', action='store_true',
                   help='Score EVERY {street}_train_*.raw.pt in --data-dir '
                        'instead of the frozen valid split. For freshly '
                        'generated eval samples in a scratch dir — the only '
                        'data that is held out with respect to nets trained '
                        'before the split was frozen.')
    args = p.parse_args()

    street = _STREETS[args.street]
    configs = []
    for spec in args.config:
        parts = spec.split(':')
        if len(parts) != 4:
            raise SystemExit(f'--config wants label:ckpt:scheme:k, got {spec!r}')
        label, ckpt, scheme, k = parts[0], parts[1], parts[2], int(parts[3])
        if scheme not in settings.bucket_schemes:
            raise SystemExit(f'{label}: unknown scheme {scheme!r} '
                             f'(one of {settings.bucket_schemes})')
        # 'a.pt+b.pt' scores an output-averaged ENSEMBLE (not weight
        # averaging — different seeds live in different basins).
        ckpts = ckpt.split('+')
        for c in ckpts:
            if not os.path.exists(c):
                raise SystemExit(f'{label}: no checkpoint at {c}')
        configs.append((label, ckpts, scheme, k))
    for _label, _ckpt, scheme, k in configs:
        _check_table(street, scheme, k)

    if args.all_files:
        import glob
        files = sorted(glob.glob(os.path.join(
            args.data_dir, f'{args.street}_train_*.raw.pt')))
        print(f'scoring ALL {len(files)} raw files in {args.data_dir}')
    else:
        split = resolve_raw_split(args.data_dir, args.street,
                                  list_dir=args.list_dir)
        print(split.describe())
        files = split.valid
    samples = _load_samples(files, args.samples)
    if not samples:
        raise SystemExit('No held-out raw samples resolved; restore them first.')
    boards = len({card_tools.board_to_key(s[0]) for s in samples})
    print(f'scoring {len(samples)} held-out samples over {boards} boards\n')

    original = (settings.bucket_scheme, settings.bucket_count)
    rows = []
    try:
        for label, ckpts, scheme, k in configs:
            _activate(scheme, k)
            members = []
            for ckpt in ckpts:
                state = torch.load(ckpt, map_location=settings.device,
                                   weights_only=True)
                # A packaged ensemble file contributes ALL its members.
                dicts = state.get('ensemble_state_dicts',
                                  [state['model_state_dict']]
                                  if 'model_state_dict' in state else None)
                if dicts is None:
                    raise SystemExit(f'{ckpt}: neither model_state_dict nor '
                                     f'ensemble_state_dicts present')
                for d in dicts:
                    member = net_builder.build_net(k)
                    member.load_state_dict(d)
                    member.to(settings.device).eval()
                    members.append(member)

            def net(x, _members=members):
                out = _members[0](x)
                for m in _members[1:]:
                    out = out + m(x)
                return out / len(_members)

            convs = {}
            floor = net_err = total = wfloor = wtotal = 0.0
            with torch.no_grad():
                for board, ranges, cfvs, pot in samples:
                    key = card_tools.board_to_key(board)
                    conv = convs.get(key)
                    if conv is None:
                        conv = BucketConversion(bucket_count=k)
                        conv.set_board(board)
                        convs[key] = conv
                    mask = card_tools.get_possible_hand_indexes(board) > 0
                    scale = max(float(pot), 1.0)

                    x = torch.zeros(2 * k + 1, dtype=settings.dtype,
                                    device=settings.device)
                    for pl in range(2):
                        x[pl * k:(pl + 1) * k] = \
                            conv.card_range_to_bucket_range(ranges[pl])
                    x[-1] = pot / settings.stack
                    out = net(x.unsqueeze(0))[0]

                    for pl in range(2):
                        true = cfvs[pl] / scale
                        pred = conv.bucket_value_to_card_value(
                            out[pl * k:(pl + 1) * k])
                        best = conv.bucket_value_to_card_value(
                            conv.card_value_to_bucket_value(true, ranges[pl]))
                        floor += (best - true)[mask].abs().mean().item() / 2
                        net_err += (pred - best)[mask].abs().mean().item() / 2
                        total += (pred - true)[mask].abs().mean().item() / 2
                        # The solve multiplies boundary CFVs by reach, so a
                        # hand's error matters in proportion to its range
                        # mass — the weighted column is the decision-relevant
                        # one; unweighted counts a 0.0001-probability hand
                        # the same as a always-continue hand.
                        w = ranges[pl] * mask
                        wsum = float(w.sum().item())
                        if wsum > 1e-9:
                            wfloor += float(
                                ((best - true).abs() * w).sum().item()) \
                                / wsum / 2
                            wtotal += float(
                                ((pred - true).abs() * w).sum().item()) \
                                / wsum / 2
            n = len(samples)
            rows.append((label, scheme, k, floor / n, net_err / n, total / n,
                         wfloor / n, wtotal / n))
    finally:
        _activate(*original)

    print(f'{"config":<12}{"scheme":>10}{"k":>6}{"floor":>9}{"net":>9}'
          f'{"floor+net":>11}{"TOTAL":>9}{"wfloor":>9}{"wTOTAL":>9}')
    for label, scheme, k, floor, net_err, total, wfloor, wtotal in rows:
        print(f'{label:<12}{scheme:>10}{k:>6}{floor:>9.4f}{net_err:>9.4f}'
              f'{floor + net_err:>11.4f}{total:>9.4f}{wfloor:>9.4f}'
              f'{wtotal:>9.4f}')
    print('\nAll columns are MAE in units of the pot, card space. '
          'TOTAL = |net - true| unweighted over valid hands; wTOTAL weights '
          'each hand by its own range mass — the decision-relevant number, '
          'since the solve multiplies boundary CFVs by reach. floor+net is '
          'the additive decomposition RETRAIN_STATUS.md tables used.')


if __name__ == '__main__':
    main()
