#!/usr/bin/env python3
"""TDD for the CFR-D gadget in the native C solver.

Oracle = the Python solver's gadget path (Resolving.resolve -> _compute, which
runs CFRDGadget per iteration). The native solver must reproduce it.

resolve() (unlike resolve_first_node) reconstructs the opponent range each CFR
iteration from a counterfactual-value bound via the CFR-D gadget. The native
solver must run that same gadget inside its C iteration loop and match.

Run: DEEPSTACK_DEVICE=cpu venv/bin/python test_native_gadget.py
"""
import os, sys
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
RESULTS = []
REL_TOL = 1e-4  # native vs python, same device: only float-order/BLAS noise


def check(name, ok, extra=""):
    RESULTS.append(ok)
    print(("  PASS " if ok else "  FAIL ") + name + (("  " + extra) if extra else ""))


def reldiff(got, ref):
    scale = float(ref.abs().max())
    return float((got - ref).abs().max()) / (scale if scale > 1.0 else 1.0)


def strat_reldiff(got, ref, player_range):
    """Reach-weighted strategy difference — the play-relevant metric. A strategy
    on a hand the player almost never holds is near-indifferent and arbitrary;
    weighting by player reach measures the difference that actually affects play
    (raw max-over-all-hands is dominated by zero-reach normalization noise)."""
    per_hand = (got - ref).abs().max(dim=0).values  # [HC] max action diff per hand
    w = player_range.detach().cpu()
    return float((per_hand * w).sum() / w.sum())


def make_node(board, pot, street):
    n = Node()
    n.board = ct.canonicalize_board(board)
    n.street = street
    n.current_player = Players.P2
    n.bets = [pot, pot]
    n.num_actions_this_round = 0
    return n


def gadget_solve(board, player_range, opp_cfvs, pot, street, iters, native,
                 warm_mode='none', warm_range=None):
    settings.cfr_iters[street] = iters
    settings.cfr_skip_iters[street] = iters // 2
    res = Resolving(force_hand_level=True, use_native=native)
    res.resolve(make_node(board, pot, street),
                player_range.clone(), opp_cfvs.clone(),
                bet_sizing=BetSizing([1.0]),
                warm_start_mode=warm_mode,
                warm_start_range=None if warm_range is None else warm_range.clone())
    r = res.resolve_results
    used_native = bool(getattr(res.lookahead, '_used_native', False))
    return r['strategy'].detach().cpu(), r['achieved_cfvs'].detach().cpu(), used_native


def case(name, board_str, pot, street, iters, warm_mode='none'):
    board = ct.string_to_board(board_str)
    torch.manual_seed(7)
    rg = RangeGenerator(); rg.set_board(board)
    pr = torch.zeros(2, 1, HC, device=settings.device)
    for p in range(2):
        rg.generate_range(pr[p])
    player_range = pr[0, 0].clone()
    # opponent CFV bound: a plausible vector restricted to board-valid hands
    mask = ct.get_possible_hand_indexes(board).to(settings.device)
    opp_cfvs = (torch.randn(HC, generator=torch.Generator().manual_seed(3)).to(settings.device)
                * 300.0) * mask
    # warm-start opponent estimate (a normalized range), used for non-'none' modes
    warm_range = None
    if warm_mode != 'none':
        wr = torch.zeros(2, 1, HC, device=settings.device)
        rg.generate_range(wr[0])
        warm_range = ct.normalize_range(board, wr[0, 0].clone())

    strat_py, cfv_py, _ = gadget_solve(board, player_range, opp_cfvs, pot, street,
                                       iters, False, warm_mode, warm_range)
    strat_na, cfv_na, used_native = gadget_solve(board, player_range, opp_cfvs, pot, street,
                                                  iters, True, warm_mode, warm_range)

    tag = f"{name}[{warm_mode}]"
    # guard against a false green: the native run must have actually used the C path
    check(f"{tag}: native path actually taken", used_native, "(else test is meaningless)")
    ds = strat_reldiff(strat_na, strat_py, player_range)
    dc = reldiff(cfv_na, cfv_py)
    check(f"{tag}: native gadget strategy == python", ds < REL_TOL, f"reach-wtd reldiff={ds:.2e}")
    check(f"{tag}: native gadget cfv == python", dc < REL_TOL, f"reldiff={dc:.2e}")


print(f"device={settings.device}")
case("river", "2s7h9dKcTd", 4000, settings.RIVER, 300)
case("turn", "2s7h9dKc", 2000, settings.TURN, 60)
case("river", "2s7h9dKcTd", 4000, settings.RIVER, 300, warm_mode='aggressive')
case("river", "2s7h9dKcTd", 4000, settings.RIVER, 300, warm_mode='conservative')
case("turn", "2s7h9dKc", 2000, settings.TURN, 60, warm_mode='aggressive')
case("turn", "2s7h9dKc", 2000, settings.TURN, 60, warm_mode='conservative')

print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
