#!/usr/bin/env python3
"""TDD for the batched CFR solver.

Oracle = the existing single-situation solver (Resolving -> lookahead.py),
which is validated and generates production data. The batched solver must
reproduce the oracle's CFVs for every situation in a batch.

Run: DEEPSTACK_DEVICE=cpu venv/bin/python test_batched_solver.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

HC = ct.HAND_COUNT
ITERS, SKIP = 200, 100
RESULTS = []


REL_TOL = 1e-4  # batched vs single, same device: only float-order differs (kernel)


def check(name, ok, extra=""):
    RESULTS.append(ok)
    print(("  PASS " if ok else "  FAIL ") + name + (("  " + extra) if extra else ""))
    return ok


def reldiff(got, ref):
    """Max abs diff relative to the value scale — the meaningful correctness metric
    (bit-identity is impossible across GPU kernels; relative float-noise is fine)."""
    scale = float(ref.abs().max())
    return float((got - ref).abs().max()) / (scale if scale > 1.0 else 1.0)


def make_situation(board_str, seed):
    board = ct.string_to_board(board_str)
    torch.manual_seed(seed)
    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(rr[p])
    return board, rr[0, 0].clone(), rr[1, 0].clone()


def single_solve(board, p1, p2, pot, street, iters=ITERS, skip=SKIP):
    settings.cfr_iters[street] = iters
    settings.cfr_skip_iters[street] = skip
    n = Node()
    n.board = ct.canonicalize_board(board)
    n.street = street
    n.current_player = Players.P2
    n.bets = [pot, pot]
    n.num_actions_this_round = 0
    res = Resolving(force_hand_level=True, use_native=False)
    res.resolve_first_node(n, p1.clone(), p2.clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players().detach().to('cpu')  # [2, HC]


# --------------------------------------------------------------- oracle sanity
print(f"device={settings.device}  iters={ITERS} skip={SKIP}")
print("== oracle sanity (single river solve) ==")
RIVER = settings.RIVER
POT = 4000
b0, p1_0, p2_0 = make_situation("2s7h9dKcTd", 1)
cfv0 = single_solve(b0, p1_0, p2_0, POT, RIVER)
check("river oracle finite", bool(torch.isfinite(cfv0).all()))
check("river oracle bounded by stack", float(cfv0.abs().max()) < settings.stack * 2,
      f"max|cfv|={float(cfv0.abs().max()):.1f}")

# --------------------------------------------------------------- batched tests
print("== batched river solver vs oracle ==")
try:
    from deepstack.datagen.batched_solver import batched_solve

    # N=1: degenerate batch must equal the single solve
    cfv_b = batched_solve([b0], [p1_0], [p2_0], POT, RIVER, iters=ITERS, skip=SKIP)
    r1 = reldiff(cfv_b[0].to('cpu'), cfv0)
    check(f"N=1 river batched == single", r1 < REL_TOL, f"reldiff={r1:.2e}")

    # N=3: each situation in the batch must match its own single solve
    sits = [make_situation(s, i) for i, s in enumerate(
        ["2s7h9dKcTd", "AsKdQc8h3c", "4d4s9hTc2c"], start=10)]
    boards = [s[0] for s in sits]
    p1s = [s[1] for s in sits]
    p2s = [s[2] for s in sits]
    singles = [single_solve(*s, POT, RIVER) for s in sits]
    cfv_batch = batched_solve(boards, p1s, p2s, POT, RIVER, iters=ITERS, skip=SKIP)
    worst = max(reldiff(cfv_batch[i].to('cpu'), singles[i]) for i in range(3))
    check(f"N=3 river each matches its single", worst < REL_TOL, f"worst reldiff={worst:.2e}")
except NotImplementedError as e:
    check("batched_solve implemented", False, f"(RED: {e})")
except Exception as e:
    import traceback
    check("batched_solve runs", False, f"({type(e).__name__}: {e})")
    traceback.print_exc()

# --------------------------------------------------------------- turn (the real target)
print("== batched turn solver vs oracle ==")
TURN = settings.TURN
TI, TS = 24, 12  # few iters — batched==single holds at any count; turn tree is big
try:
    tsits = [make_situation(s, i) for i, s in enumerate(["2s7h9dKc", "AsKdQc8h"], start=20)]
    tboards = [x[0] for x in tsits]
    tp1 = [x[1] for x in tsits]
    tp2 = [x[2] for x in tsits]
    tsingles = [single_solve(x[0], x[1], x[2], POT, TURN, iters=TI, skip=TS) for x in tsits]
    check("turn oracle finite", all(bool(torch.isfinite(c).all()) for c in tsingles))
    tbatch = batched_solve(tboards, tp1, tp2, POT, TURN, iters=TI, skip=TS)
    worst = max(reldiff(tbatch[i].to('cpu'), tsingles[i]) for i in range(len(tsits)))
    check("N=2 turn each matches its single", worst < REL_TOL, f"worst reldiff={worst:.2e}")
except NotImplementedError as e:
    check("turn batched implemented", False, f"(RED: {e})")
except Exception as e:
    import traceback
    check("turn batched runs", False, f"({type(e).__name__}: {e})")
    traceback.print_exc()

print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
