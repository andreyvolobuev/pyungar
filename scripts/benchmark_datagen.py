#!/usr/bin/env python3
"""Benchmark data generation speed across device and worker configurations.

Measures seconds-per-sample for turn, flop, and auxiliary data generation
under different settings (CPU vs MPS, varying worker counts), then
extrapolates to the full dataset size.

Usage:
    cd deepstack_nlhe
    python scripts/benchmark_datagen.py                      # all available streets
    python scripts/benchmark_datagen.py --streets turn        # turn only
    python scripts/benchmark_datagen.py --turn-count 3        # fewer samples (faster)
    python scripts/benchmark_datagen.py --streets turn --turn-count 10  # more accurate
"""

import sys
import os
import json
import time
import tempfile
import shutil
import subprocess
import argparse

_RESULT_MARKER = '__BENCH_RESULT__'

_SINGLE_MODE = '--run-single' in sys.argv
if _SINGLE_MODE:
    if '--device' in sys.argv:
        _idx = sys.argv.index('--device')
        if _idx + 1 < len(sys.argv):
            os.environ['DEEPSTACK_DEVICE'] = sys.argv[_idx + 1]

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Single-benchmark mode (called as subprocess)
# ---------------------------------------------------------------------------

def _run_single_turn_flop(args):
    """Run a single benchmark for turn or flop data."""
    import torch
    from deepstack import settings
    from deepstack.datagen.data_generation import generate_data, generate_data_parallel, set_verbose
    set_verbose(False)

    street_map = {'turn': settings.TURN, 'flop': settings.FLOP}
    street_int = street_map[args.street]

    raw_nn = None
    if args.street == 'flop':
        from deepstack.nets.value_nn import ValueNn
        raw_nn = ValueNn(settings.TURN)

    tmpdir = tempfile.mkdtemp(prefix='bench_')
    save_prefix = os.path.join(tmpdir, f'{args.street}_bench')

    force_hand_level = (args.street == 'turn')

    torch.manual_seed(42)

    t0 = time.time()
    if args.workers > 1:
        generate_data_parallel(
            street=street_int,
            data_count=args.count,
            save_prefix=save_prefix,
            raw_nn=raw_nn,
            batch_board_size=args.batch_board_size,
            num_workers=args.workers,
            force_hand_level=force_hand_level,
        )
    else:
        generate_data(
            street=street_int,
            data_count=args.count,
            save_prefix=save_prefix,
            raw_nn=raw_nn,
            batch_board_size=args.batch_board_size,
            force_hand_level=force_hand_level,
        )
    elapsed = time.time() - t0

    shutil.rmtree(tmpdir, ignore_errors=True)

    result = {
        'street': args.street,
        'device': str(settings.device),
        'workers': args.workers,
        'count': args.count,
        'batch_board_size': args.batch_board_size,
        'elapsed_s': round(elapsed, 2),
        'sec_per_sample': round(elapsed / max(args.count, 1), 2),
    }
    print(f'\n{_RESULT_MARKER}{json.dumps(result)}')


def _run_single_aux(args):
    """Run a single benchmark for auxiliary data."""
    import torch
    from deepstack import settings
    from deepstack.nets.value_nn import ValueNn
    from deepstack.datagen.data_generation import generate_aux_data_direct

    flop_nn = ValueNn(settings.FLOP)

    tmpdir = tempfile.mkdtemp(prefix='bench_')
    save_prefix = os.path.join(tmpdir, 'aux_bench')

    torch.manual_seed(42)

    t0 = time.time()
    generate_aux_data_direct(args.count, save_prefix, flop_nn)
    elapsed = time.time() - t0

    shutil.rmtree(tmpdir, ignore_errors=True)

    result = {
        'street': 'aux',
        'device': str(settings.device),
        'workers': 1,
        'count': args.count,
        'batch_board_size': 1,
        'elapsed_s': round(elapsed, 2),
        'sec_per_sample': round(elapsed / max(args.count, 1), 4),
    }
    print(f'\n{_RESULT_MARKER}{json.dumps(result)}')


# ---------------------------------------------------------------------------
# Orchestrator helpers
# ---------------------------------------------------------------------------

def _spawn_benchmark(street, device, workers, count, batch_board_size):
    """Spawn a subprocess for one benchmark configuration."""
    script = os.path.abspath(__file__)
    project_dir = os.path.dirname(os.path.dirname(script))

    cmd = [
        sys.executable, script,
        '--run-single',
        '--street', street,
        '--device', device,
        '--workers', str(workers),
        '--count', str(count),
        '--batch-board-size', str(batch_board_size),
    ]

    label = f'street={street}, device={device}, workers={workers}'
    if batch_board_size > 1:
        label += f', bbs={batch_board_size}'
    print(f'  [{street}] {label}, count={count} ...', end=' ', flush=True)

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=7200,
            cwd=project_dir,
        )

        for line in proc.stdout.split('\n'):
            if _RESULT_MARKER in line:
                json_str = line.split(_RESULT_MARKER, 1)[1]
                result = json.loads(json_str)
                print(f'{result["sec_per_sample"]:.2f} sec/sample '
                      f'({_fmt_time(result["elapsed_s"])} total)')
                return result

        wall = time.time() - t0
        print(f'FAILED (exit {proc.returncode}, {wall:.0f}s)')
        err_lines = proc.stderr.strip().split('\n')[-5:]
        for line in err_lines:
            print(f'    {line}')
        return None

    except subprocess.TimeoutExpired:
        print('TIMEOUT (>2h)')
        return None


def _fmt_time(seconds):
    if seconds < 60:
        return f'{seconds:.1f}s'
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f'{int(m)}m{int(s)}s'
    if seconds < 86400:
        h, rem = divmod(seconds, 3600)
        m = rem // 60
        return f'{int(h)}h{int(m)}m'
    d, rem = divmod(seconds, 86400)
    h = rem // 3600
    return f'{int(d)}d{int(h)}h'


def _nn_exists(street_name):
    """Check if a required NN model file exists (without importing settings)."""
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(project_dir, 'data', 'models')
    if street_name == 'flop':
        return os.path.exists(os.path.join(model_dir, 'turn_value_net.pt'))
    if street_name == 'aux':
        return os.path.exists(os.path.join(model_dir, 'flop_value_net.pt'))
    return True


def _print_results(results, target_counts):
    """Print comparison table with extrapolations."""
    if not results:
        print('\nNo benchmark results collected.')
        return

    by_street = {}
    for r in results:
        by_street.setdefault(r['street'], []).append(r)

    for street in ('turn', 'flop', 'aux'):
        runs = by_street.get(street)
        if not runs:
            continue
        target = target_counts.get(street, 0)

        print(f'\n{"=" * 75}')
        print(f'  {street.upper()} DATA  (target: {target:,} samples)')
        print(f'{"=" * 75}')
        header = (f'  {"Config":<32} {"Count":>5} {"Time":>8} '
                  f'{"sec/smpl":>9} {"Full dataset":>13}')
        print(header)
        print(f'  {"-" * 32} {"-" * 5} {"-" * 8} {"-" * 9} {"-" * 13}')

        for r in sorted(runs, key=lambda x: x['sec_per_sample']):
            dev = r['device']
            w = r['workers']
            bbs = r.get('batch_board_size', 1)
            cfg = f'{dev}, {w}w'
            if bbs > 1:
                cfg += f', bbs={bbs}'

            extrap = r['sec_per_sample'] * target
            print(f'  {cfg:<32} {r["count"]:>5} '
                  f'{_fmt_time(r["elapsed_s"]):>8} '
                  f'{r["sec_per_sample"]:>9.2f} '
                  f'{_fmt_time(extrap):>13}')

        if len(runs) > 1:
            best = min(runs, key=lambda x: x['sec_per_sample'])
            worst = max(runs, key=lambda x: x['sec_per_sample'])
            if best['sec_per_sample'] > 0:
                speedup = worst['sec_per_sample'] / best['sec_per_sample']
                print(f'\n  Best config: {best["device"]}, {best["workers"]}w '
                      f'({best["sec_per_sample"]:.2f} sec/sample)')
                print(f'  Max speedup: {speedup:.1f}x over worst config')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Benchmark data generation speed across configurations')

    parser.add_argument('--run-single', action='store_true',
                        help=argparse.SUPPRESS)
    parser.add_argument('--street', type=str, help=argparse.SUPPRESS)
    parser.add_argument('--device', type=str, default='cpu',
                        help=argparse.SUPPRESS)
    parser.add_argument('--workers', type=int, default=1,
                        help=argparse.SUPPRESS)
    parser.add_argument('--count', type=int, default=5,
                        help=argparse.SUPPRESS)
    parser.add_argument('--batch-board-size', type=int, default=1,
                        help=argparse.SUPPRESS)

    parser.add_argument('--streets', nargs='+', default=None,
                        choices=['turn', 'flop', 'aux'],
                        help='Streets to benchmark (default: all available)')
    parser.add_argument('--turn-count', type=int, default=5,
                        help='Samples per turn config (default: 5)')
    parser.add_argument('--flop-count', type=int, default=5,
                        help='Samples per flop config (default: 5)')
    parser.add_argument('--aux-count', type=int, default=100,
                        help='Samples per aux config (default: 100)')
    args = parser.parse_args()

    # --- Single-benchmark subprocess mode ---
    if args.run_single:
        if args.street == 'aux':
            _run_single_aux(args)
        else:
            _run_single_turn_flop(args)
        return

    # --- Orchestrator mode ---
    print('=' * 75)
    print('  DeepStack NLHE — Data Generation Benchmark')
    print('=' * 75)

    streets = list(args.streets or ['turn', 'flop', 'aux'])

    if 'flop' in streets and not _nn_exists('flop'):
        print('\n  [SKIP] Flop: trained turn NN not found '
              '(data/models/turn_value_net.pt)')
        streets.remove('flop')
    if 'aux' in streets and not _nn_exists('aux'):
        print('\n  [SKIP] Aux: trained flop NN not found '
              '(data/models/flop_value_net.pt)')
        streets.remove('aux')

    if not streets:
        print('\nNo streets available to benchmark. '
              'Train required NNs first or use --streets turn.')
        return

    has_mps = False
    try:
        import torch
        has_mps = (hasattr(torch.backends, 'mps')
                   and torch.backends.mps.is_available())
    except Exception:
        pass

    cpu_count = os.cpu_count() or 1
    perf_cores = max(1, cpu_count - 4)

    print(f'\n  Streets:     {", ".join(streets)}')
    print(f'  MPS:         {"available" if has_mps else "not available"}')
    print(f'  CPU cores:   {cpu_count} (using up to {perf_cores} workers)')
    print(f'  Turn count:  {args.turn_count} samples/config')
    print(f'  Flop count:  {args.flop_count} samples/config')
    print(f'  Aux count:   {args.aux_count} samples/config')

    target_counts = {
        'turn': 100_000,
        'flop': 50_000,
        'aux': 1_000_000,
    }

    # (device, workers, batch_board_size)
    turn_configs = [
        ('cpu', 1, 1),
        ('cpu', 4, 1),
        ('cpu', 8, 1),
        ('cpu', perf_cores, 1),
    ]
    if has_mps:
        turn_configs.insert(1, ('mps', 1, 1))

    flop_configs = [
        ('cpu', 1, 20),
        ('cpu', 8, 20),
        ('cpu', perf_cores, 20),
    ]
    if has_mps:
        flop_configs.insert(1, ('mps', 1, 20))

    aux_configs = [('cpu', 1, 1)]
    if has_mps:
        aux_configs.append(('mps', 1, 1))

    all_results = []

    if 'turn' in streets:
        print(f'\n--- TURN benchmarks ({args.turn_count} samples each) ---')
        for dev, w, bbs in turn_configs:
            r = _spawn_benchmark('turn', dev, w, args.turn_count, bbs)
            if r:
                all_results.append(r)

    if 'flop' in streets:
        print(f'\n--- FLOP benchmarks ({args.flop_count} samples each) ---')
        for dev, w, bbs in flop_configs:
            r = _spawn_benchmark('flop', dev, w, args.flop_count, bbs)
            if r:
                all_results.append(r)

    if 'aux' in streets:
        print(f'\n--- AUX benchmarks ({args.aux_count} samples each) ---')
        for dev, w, bbs in aux_configs:
            r = _spawn_benchmark('aux', dev, w, args.aux_count, bbs)
            if r:
                all_results.append(r)

    _print_results(all_results, target_counts)

    results_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'benchmark_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'system': {
                'cpu_count': cpu_count,
                'mps_available': has_mps,
            },
            'target_counts': target_counts,
            'results': all_results,
        }, f, indent=2)
    print(f'\nRaw results saved to {results_file}')


if __name__ == '__main__':
    main()
