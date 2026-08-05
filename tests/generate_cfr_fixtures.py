#!/usr/bin/env python3
"""Generate golden CFR test fixtures for validating the C extension.

Each fixture is a complete CFR solve: inputs (board, ranges, pot) and
outputs (avg_cfvs, avg_strategy, children_cfvs). The Python CFR is
treated as the reference implementation.

Usage:
    cd deepstack_nlhe
    python tests/generate_cfr_fixtures.py --count 1000
    python tests/generate_cfr_fixtures.py --count 1000 --workers 8
    python tests/generate_cfr_fixtures.py --count 10 --checkpoints  # with per-iteration checkpoints
"""

import sys
import os
import argparse
import time
import random
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Force CPU for reproducible fixtures (MPS/CUDA accumulate float32 differently)
os.environ['DEEPSTACK_DEVICE'] = 'cpu'

import torch
import numpy as np

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node

HC = card_tools.HAND_COUNT

# Paper pot distribution (same as data_generation.py)
_POT_INTERVALS = [
    (100, 200),
    (200, 400),
    (400, 2000),
    (2000, 6000),
    (6000, 19951),
]


def _sample_pot() -> int:
    lo, hi = random.choice(_POT_INTERVALS)
    return random.randint(lo, hi - 1)


def _random_board(street: int) -> torch.Tensor:
    num_cards = settings.board_cards_cumulative[street]
    cards = random.sample(range(settings.card_count), num_cards)
    return card_tools.canonicalize_board(torch.tensor(cards, dtype=torch.long))


def generate_one_fixture(fixture_id: int, street: int = settings.TURN,
                         checkpoints: bool = False,
                         checkpoint_interval: int = 100) -> dict:
    """Generate a single CFR fixture.

    Args:
        fixture_id: unique ID for this fixture.
        street: which street (default TURN).
        checkpoints: if True, also save intermediate CFR state every
            checkpoint_interval iterations (for debugging C extension).
        checkpoint_interval: iterations between checkpoints.

    Returns:
        dict with 'inputs' and 'outputs' (and optionally 'checkpoints').
    """
    board = _random_board(street)
    pot = _sample_pot()

    range_gen = RangeGenerator()
    range_gen.set_board(board)
    ranges = torch.zeros(2, HC, dtype=settings.dtype, device=settings.device)
    range_gen.generate_range(ranges[:1])  # P1
    range_gen.generate_range(ranges[1:])  # P2

    p1_range = ranges[0]
    p2_range = ranges[1]

    # Build the node (same as data_generation.py)
    node = Node()
    node.board = board.clone()
    node.street = street
    node.current_player = Players.P1 if street == settings.PREFLOP else Players.P2
    node.bets = [pot, pot]
    node.num_actions_this_round = 0

    # Solve
    resolving = Resolving(force_hand_level=True, linear_averaging=False)
    resolving.resolve_first_node(node, p1_range, p2_range, nn_value=None)
    results = resolving.resolve_results

    # Collect outputs
    root = resolving.lookahead.tree
    num_actions = len(root.children)

    outputs = {
        'root_cfvs_both': root.avg_cfvs.clone().cpu(),
        'avg_strategy': root.avg_strategy.clone().cpu() if root.avg_strategy is not None else None,
        'num_actions': num_actions,
        'num_nodes': len(resolving.lookahead._forward_order),
    }

    # Children avg_cfvs (for cross-checking)
    children_avg_cfvs = []
    for child in root.children:
        children_avg_cfvs.append(child.avg_cfvs.clone().cpu())
    outputs['children_avg_cfvs'] = children_avg_cfvs

    fixture = {
        'fixture_id': fixture_id,
        'inputs': {
            'board': board.cpu(),
            'pot': pot,
            'p1_range': p1_range.clone().cpu(),
            'p2_range': p2_range.clone().cpu(),
            'street': street,
            'current_player': node.current_player,
        },
        'outputs': outputs,
    }

    return fixture


def _worker_generate(args: dict) -> list:
    """Worker function for parallel fixture generation."""
    worker_id = args['worker_id']
    fixture_ids = args['fixture_ids']
    street = args['street']
    checkpoints = args['checkpoints']
    save_dir = args['save_dir']

    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    seed = worker_id * 100003 + int(time.time() * 1000) % (2**31)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)

    generated = []
    for i, fid in enumerate(fixture_ids):
        t0 = time.time()
        try:
            fixture = generate_one_fixture(fid, street=street, checkpoints=checkpoints)
            path = os.path.join(save_dir, f'case_{fid:04d}.pt')
            torch.save(fixture, path)
            elapsed = time.time() - t0
            print(f'  [W{worker_id:02d}] fixture {fid:4d} — '
                  f'{fixture["outputs"]["num_nodes"]} nodes, '
                  f'pot={fixture["inputs"]["pot"]}, '
                  f'{elapsed:.1f}s', flush=True)
            generated.append(fid)
        except Exception as e:
            print(f'  [W{worker_id:02d}] fixture {fid:4d} FAILED: {e}', flush=True)

    return generated


def main():
    parser = argparse.ArgumentParser(description='Generate golden CFR test fixtures')
    parser.add_argument('--count', type=int, default=1000,
                        help='Number of fixtures to generate (default: 1000)')
    parser.add_argument('--workers', '-w', type=int, default=0,
                        help='Parallel workers (0 = auto, 1 = single process)')
    parser.add_argument('--street', type=int, default=settings.TURN,
                        help=f'Street to generate for (default: {settings.TURN} = TURN)')
    parser.add_argument('--checkpoints', action='store_true',
                        help='Save per-iteration checkpoints (slow, for debugging)')
    parser.add_argument('--output-dir', type=str,
                        default=os.path.join(os.path.dirname(__file__), 'fixtures'),
                        help='Output directory for fixtures')
    parser.add_argument('--start-id', type=int, default=0,
                        help='Starting fixture ID (for resuming)')
    parser.add_argument('--force', action='store_true',
                        help='Regenerate fixtures even if the files exist. '
                             'REQUIRED after any change that alters solver '
                             'output (e.g. lookahead tree shape): goldens '
                             'must match what the current Python reference '
                             'produces.')
    args = parser.parse_args()

    save_dir = args.output_dir
    os.makedirs(save_dir, exist_ok=True)

    # Skip already generated fixtures (unless --force)
    existing = set()
    if not args.force:
        for f in os.listdir(save_dir):
            if f.startswith('case_') and f.endswith('.pt'):
                try:
                    fid = int(f.replace('case_', '').replace('.pt', ''))
                    existing.add(fid)
                except ValueError:
                    pass

    all_ids = [i for i in range(args.start_id, args.start_id + args.count)
               if i not in existing]

    if len(all_ids) < args.count:
        print(f'Skipping {args.count - len(all_ids)} already-generated fixtures')

    if not all_ids:
        print('All fixtures already exist. Nothing to do.')
        return

    print(f'Generating {len(all_ids)} CFR fixtures (street={args.street})')
    print(f'Output: {save_dir}')
    print(f'Device: {settings.device}')

    num_workers = args.workers
    if num_workers == 0:
        num_workers = max(1, mp.cpu_count() - 2)

    t0 = time.time()

    if num_workers <= 1:
        # Single process
        random.seed(42)
        torch.manual_seed(42)
        np.random.seed(42)

        for i, fid in enumerate(all_ids):
            ts = time.time()
            try:
                fixture = generate_one_fixture(fid, street=args.street,
                                               checkpoints=args.checkpoints)
                path = os.path.join(save_dir, f'case_{fid:04d}.pt')
                torch.save(fixture, path)
                elapsed = time.time() - ts
                total_elapsed = time.time() - t0
                avg = total_elapsed / (i + 1)
                remaining = avg * (len(all_ids) - i - 1)
                print(f'  [{i+1}/{len(all_ids)}] fixture {fid:4d} — '
                      f'{fixture["outputs"]["num_nodes"]} nodes, '
                      f'pot={fixture["inputs"]["pot"]}, '
                      f'{elapsed:.1f}s (ETA: {remaining/60:.0f}min)', flush=True)
            except Exception as e:
                print(f'  fixture {fid:4d} FAILED: {e}', flush=True)
    else:
        # Multi-process
        print(f'Using {num_workers} workers')

        # Force CPU for workers
        saved_device = os.environ.get('DEEPSTACK_DEVICE')
        os.environ['DEEPSTACK_DEVICE'] = 'cpu'

        # Distribute fixture IDs across workers
        worker_args = []
        for w in range(num_workers):
            ids = [all_ids[i] for i in range(w, len(all_ids), num_workers)]
            if ids:
                worker_args.append({
                    'worker_id': w,
                    'fixture_ids': ids,
                    'street': args.street,
                    'checkpoints': args.checkpoints,
                    'save_dir': save_dir,
                })

        method = 'fork' if sys.platform == 'linux' else 'spawn'
        ctx = mp.get_context(method)
        with ctx.Pool(len(worker_args)) as pool:
            results = pool.map(_worker_generate, worker_args)

        if saved_device is not None:
            os.environ['DEEPSTACK_DEVICE'] = saved_device
        else:
            os.environ.pop('DEEPSTACK_DEVICE', None)

        total_generated = sum(len(r) for r in results)
        print(f'\nGenerated {total_generated} fixtures')

    elapsed = time.time() - t0
    total_files = len([f for f in os.listdir(save_dir) if f.endswith('.pt')])
    print(f'\nDone in {elapsed/60:.1f} min ({elapsed/max(len(all_ids),1):.1f}s/fixture)')
    print(f'Total fixtures in {save_dir}: {total_files}')


if __name__ == '__main__':
    main()
