#!/usr/bin/env python3
"""Phase 0 microbenchmark — IS a batched GPU (MPS) CFR solver worth building?

Answers GO/NO-GO WITHOUT writing the solver, by measuring the ceiling:
  A1  matmul GFLOPS (the 1326x1326 terminal-equity op) — MPS vs CPU/Accelerate
  A2  vector-op throughput (regret-matching / range-propagation) — the memory-bound part
  A3  per-op overhead (predicts the Python node-loop cost on MPS)
  A4  blended speedup projection for a batched solver (assumptions printed)
  B   (smoke test) one real turn solve via lookahead.py on settings.device,
      + correctness vs the CPU oracle (loose — different float order, NOT bit-identical)

CRITICAL for honest timing: warms up (first MPS op compiles shaders) and
synchronizes (MPS is async) around every timed region.

RUN (two passes; A is identical across passes, B needs cpu-first to save the oracle):
  DEEPSTACK_DEVICE=cpu venv/bin/python _gpu_bench.py     # baseline + saves oracle CFVs
  DEEPSTACK_DEVICE=mps venv/bin/python _gpu_bench.py     # mps numbers + compares to oracle
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

HC = 1326
ORACLE = f"/tmp/_gpu_bench_oracle_{os.environ.get('BENCH_POT', '4000')}.pt"


def have(dev):
    if dev == 'cpu':
        return True
    if dev == 'mps':
        return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    if dev == 'cuda':
        return torch.cuda.is_available()
    return False


def sync(dev):
    if dev == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()
    elif dev == 'cuda':
        torch.cuda.synchronize()


def free(dev):
    """Drop cached device memory between cases so the batch sweep doesn't pile up."""
    if dev == 'mps' and hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
        torch.mps.empty_cache()
    elif dev == 'cuda':
        torch.cuda.empty_cache()


DEVICES = [d for d in ('cpu', 'mps', 'cuda') if have(d)]


def bench(op, dev, iters=50, warmup=10):
    """Return seconds/call, with warmup + device sync (MPS is async)."""
    for _ in range(warmup):
        op()
    sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        op()
    sync(dev)
    return (time.perf_counter() - t) / iters


print(f"torch {torch.__version__}  |  devices: {DEVICES}")
print("=" * 64)

# ------------------------------------------------------------------ A1
print("\n=== A1: terminal-equity matmul — achieved GFLOPS ===")
print(f"{'shape':<26}" + "".join(f"{d:>12}" for d in DEVICES) + f"{'mps/cpu':>10}")


def make_mm(M, dev):
    a = torch.randn(M, HC, device=dev, dtype=torch.float32)
    b = torch.randn(HC, HC, device=dev, dtype=torch.float32)
    out = torch.empty(M, HC, device=dev, dtype=torch.float32)
    return (lambda: torch.mm(a, b, out=out)), 2.0 * M * HC * HC


def make_bmm(B, M, dev):
    a = torch.randn(B, M, HC, device=dev, dtype=torch.float32)
    b = torch.randn(B, HC, HC, device=dev, dtype=torch.float32)
    out = torch.empty(B, M, HC, device=dev, dtype=torch.float32)
    return (lambda: torch.bmm(a, b, out=out)), 2.0 * B * M * HC * HC


# (label, factory). B = batched situations (diff boards => own matrix via bmm),
# M = nodes/group. Effective GPU width = B*M. Sweep B to find the CPU->GPU crossover
# and the plateau. mm K=2048 = many node-rows sharing ONE board matrix (same-board
# batching / depth-vectorised form — the most GPU-friendly shape).
MM_CASES = [
    ('mm  K=1  (skinny, batch=1)', lambda d: make_mm(1, d)),
    ('mm  K=16',                   lambda d: make_mm(16, d)),
    ('bmm B=16  M=8',              lambda d: make_bmm(16, 8, d)),
    ('bmm B=64  M=8',              lambda d: make_bmm(64, 8, d)),
    ('bmm B=256 M=8',              lambda d: make_bmm(256, 8, d)),
    ('bmm B=512 M=8',              lambda d: make_bmm(512, 8, d)),
    ('mm  K=2048 (1 board)',       lambda d: make_mm(2048, d)),
]

a1_gflops = {}  # device -> {label: gflops}
for d in DEVICES:
    a1_gflops[d] = {}
for label, factory in MM_CASES:
    row = f"{label:<26}"
    g = {}
    for d in DEVICES:
        op, flops = factory(d)
        sec = bench(op, d)
        g[d] = flops / sec / 1e9
        a1_gflops[d][label] = g[d]
        row += f"{g[d]:>11.0f}G"
        del op
        free(d)
    if 'mps' in g and 'cpu' in g and g['cpu'] > 0:
        row += f"{g['mps'] / g['cpu']:>9.2f}x"
    print(row)
print(f"  note: equity matrix = {HC * HC * 4 / 1e6:.1f} MB each; bmm batch B costs"
      f" ~B*{HC * HC * 4 / 1e6:.1f} MB of matrices -> this bounds B on a given GPU's VRAM.")

# ------------------------------------------------------------------ A2
print("\n=== A2: vector ops (regret-match + range-prop, memory-bound) — GB/s ===")
print(f"{'shape [na,B,HC]':<26}" + "".join(f"{d:>12}" for d in DEVICES) + f"{'mps/cpu':>10}")


def make_vec(na, B, dev):
    regrets = torch.randn(na, B, HC, device=dev, dtype=torch.float32)
    rng = torch.randn(B, HC, device=dev, dtype=torch.float32)
    strat = torch.empty(na, B, HC, device=dev, dtype=torch.float32)
    out = torch.empty(na, B, HC, device=dev, dtype=torch.float32)

    def op():
        torch.clamp(regrets, min=1e-9, out=strat)        # regret+
        s = strat.sum(dim=0, keepdim=True)               # normaliser
        strat.div_(s)                                    # strategy
        torch.mul(strat, rng.unsqueeze(0), out=out)      # range propagation
    # ~5 streaming passes over na*B*HC float32
    return op, 5.0 * na * B * HC * 4


a2_gbs = {}
for B in (16, 64, 256):
    row = f"{'[5,%d,1326]' % B:<26}"
    g = {}
    for d in DEVICES:
        op, nbytes = make_vec(5, B, d)
        sec = bench(op, d)
        g[d] = nbytes / sec / 1e9
        row += f"{g[d]:>10.1f}GB"
        if B == 256:
            a2_gbs[d] = g[d]
    if 'mps' in g and 'cpu' in g and g['cpu'] > 0:
        row += f"{g['mps'] / g['cpu']:>9.2f}x"
    print(row)

# ------------------------------------------------------------------ A3
print("\n=== A3: per-op dispatch overhead (predicts Python node-loop cost) ===")
a3_us = {}
for d in DEVICES:
    a = torch.zeros(1, device=d, dtype=torch.float32)
    sec = bench(lambda: a.add_(1.0), d, iters=300, warmup=30)
    a3_us[d] = sec * 1e6
    print(f"  {d:<5}: {a3_us[d]:8.1f} us / trivial op")

# ------------------------------------------------------------------ A4
print("\n=== A4: projected batched-solver speedup (assumptions stated) ===")
if 'mps' in DEVICES and 'cpu' in DEVICES:
    mm_speed = a1_gflops['mps'].get('bmm B=256 M=8', 0) / max(a1_gflops['cpu'].get('bmm B=256 M=8', 1e-9), 1e-9)
    vec_speed = a2_gbs.get('mps', 0) / max(a2_gbs.get('cpu', 1e-9), 1e-9)
    MM_FRAC = 0.55  # share of solve in the O(HC^2) terminal matmul (from fold-reduction = 1.75x)
    if mm_speed > 0 and vec_speed > 0:
        blended = 1.0 / (MM_FRAC / mm_speed + (1 - MM_FRAC) / vec_speed)
    else:
        blended = float('nan')
    print(f"  matmul MPS/CPU (bmm B=256) : {mm_speed:5.2f}x")
    print(f"  vector MPS/CPU (B=256)     : {vec_speed:5.2f}x")
    print(f"  blended (assume {int(MM_FRAC*100)}% matmul): {blended:5.2f}x  (per-core, vs ONE cpu core)")
    print(f"  NOTE: current prod = 6 cpu workers in parallel; GPU must beat ~4-6x one core.")
    print(f"  -> pick production batch B from the A1 sweep: smallest B near the GFLOPS")
    print(f"     plateau that already beats CPU comfortably (and fits VRAM, see note).")
    # node-loop overhead caveat
    NODES, ITERS = 150, 1000  # rough turn tree; the real solver should measure NODES
    for B in (64, 256):
        loop_s = NODES * ITERS * a3_us['mps'] / 1e6
        print(f"  Python node-loop on MPS: ~{NODES}x{ITERS} ops = {loop_s:5.1f}s/batch"
              f"  -> {loop_s / B * 1000:6.1f} ms/situation at B={B}")
    print("  (if ms/situation overhead >> compute/situation, need bigger B or depth-vectorization)")
else:
    print("  need both cpu and mps present for projection")

# ------------------------------------------------------------------ B
print("\n=== B: end-to-end smoke test — one turn solve on settings.device ===")
try:
    from deepstack import settings
    from deepstack.cards import card_tools as ct
    from deepstack.cards.range_generator import RangeGenerator
    from deepstack.solver.resolving import Resolving
    from deepstack.solver.tree_builder import Node
    from deepstack.solver.bet_sizing import BetSizing
    from deepstack.settings import Players

    dev = str(settings.device)
    ITERS_B = 200  # reduced for a quick smoke test (decision is Part A, not this)
    settings.cfr_iters[settings.TURN] = ITERS_B
    settings.cfr_skip_iters[settings.TURN] = ITERS_B // 2
    board = ct.string_to_board("2s7h9dKc")
    pot = int(os.environ.get('BENCH_POT', '4000'))

    def gen_ranges():
        # range gen uses torch.rand on settings.device -> CPU and MPS give DIFFERENT
        # streams for the same seed. So generate ONCE (cpu pass) and reuse the SAVED
        # tensor in the mps pass => byte-identical inputs for the correctness compare.
        torch.manual_seed(123)
        rg = RangeGenerator(); rg.set_board(board)
        rr = torch.zeros(2, 1, HC, device=settings.device)
        for p in range(2):
            rg.generate_range(rr[p])
        return rr

    def solve_with(rr, use_native):
        n = Node(); n.board = ct.canonicalize_board(board); n.street = settings.TURN
        n.current_player = Players.P2; n.bets = [pot, pot]; n.num_actions_this_round = 0
        t = time.perf_counter()
        res = Resolving(force_hand_level=True, use_native=use_native)
        res.resolve_first_node(n, rr[0, 0].clone(), rr[1, 0].clone(), bet_sizing=BetSizing([1.0]))
        sync(settings.device.type)
        return time.perf_counter() - t, res.get_root_cfv_both_players().detach().to('cpu')

    print(f"  device={dev}  iters={ITERS_B}  pot={pot}  board=2s7h9dKc")
    oracle = torch.load(ORACLE) if os.path.exists(ORACLE) else None
    if oracle is not None and 'rr' not in oracle:
        oracle = None  # stale format -> ignore

    if settings.device.type == 'cpu':
        rr = gen_ranges()
        t_py, cfv_py = solve_with(rr, use_native=False)
        t_na, cfv_na = solve_with(rr, use_native=True)        # SAME rr, SAME pot
        print(f"  PyTorch-cpu : {t_py:7.2f}s  max|cfv|={float(cfv_py.abs().max()):.1f} "
              f"(sane <~pot={pot}), finite={bool(torch.isfinite(cfv_py).all())}")
        print(f"  native-C    : {t_na:7.2f}s  (oracle)")
        print(f"  PyTorch-cpu vs native-C maxdiff: {float((cfv_py - cfv_na).abs().max()):.3e}")
        torch.save({'rr': rr.to('cpu'), 'cfv_py_cpu': cfv_py, 'cfv_native': cfv_na}, ORACLE)
        print(f"  saved oracle (ranges + CFVs) -> {ORACLE}")
        print(f"  now run with DEEPSTACK_DEVICE=mps to compare on the IDENTICAL ranges")
    elif oracle is not None:
        rr = oracle['rr'].to(settings.device)                 # IDENTICAL saved ranges
        t_py, cfv_py = solve_with(rr, use_native=False)
        print(f"  PyTorch-{dev}: {t_py:7.2f}s  max|cfv|={float(cfv_py.abs().max()):.1f} "
              f"(sane <~pot={pot}), finite={bool(torch.isfinite(cfv_py).all())}")
        print(f"  inputs = byte-identical saved ranges + pot={pot} + same board")
        print(f"  {dev} vs PyTorch-cpu maxdiff: {float((cfv_py - oracle['cfv_py_cpu']).abs().max()):.3e}")
        print(f"  {dev} vs native-C   maxdiff: {float((cfv_py - oracle['cfv_native']).abs().max()):.3e}")
        print(f"  (expect ~1e-3..1e-2 from float-order at {ITERS_B} iters; NaN/huge = real bug)")
    else:
        rr = gen_ranges()
        t_py, cfv_py = solve_with(rr, use_native=False)
        print(f"  PyTorch-{dev}: {t_py:7.2f}s  max|cfv|={float(cfv_py.abs().max()):.1f}, "
              f"finite={bool(torch.isfinite(cfv_py).all())}")
        print(f"  NO oracle at {ORACLE} -> ranges generated on {dev} (TIMING ONLY, not comparable)")
        print(f"  run DEEPSTACK_DEVICE=cpu first for the identical-ranges correctness check")
except Exception as e:
    import traceback
    print(f"  Part B FAILED on {os.environ.get('DEEPSTACK_DEVICE','auto')}: {type(e).__name__}: {e}")
    print("  (an unsupported-op error on MPS is itself useful signal — it sizes the porting work)")
    traceback.print_exc()

print("\n" + "=" * 64)
print("READ THE NUMBERS:")
print("  GO (laptop)  if A1 bmm mps/cpu >~3x AND A4 blended >~2x AND B runs clean")
print("  NO-GO laptop if A1 bmm mps/cpu <~1.5x (Accelerate/AMX already wins) — but")
print("               a discrete cloud GPU (own VRAM bw + tensor cores) is still the real prize.")
