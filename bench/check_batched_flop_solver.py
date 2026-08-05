#!/usr/bin/env python3
"""Batched flop solver vs single-situation reference (oracle = Resolving).

Correctness contract: for N flop situations sharing ONE board and ONE pot
(different ranges), batched_flop_solve(...)[i] equals the single-situation
depth-limited solve (Resolving + NextRoundValue at the flop->turn boundary)
to float tolerance.

Usage:
    cd deepstack_nlhe
    DEEPSTACK_DEVICE=cpu venv/bin/python test_batched_flop_solver.py
"""

import os
import sys
import time

os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from deepstack import settings

ITERS, SKIP = 100, 50
settings.cfr_iters = {k: ITERS for k in settings.cfr_iters}
settings.cfr_skip_iters = {k: SKIP for k in settings.cfr_skip_iters}

from deepstack.cards import card_tools as ct
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.nets.value_nn import ValueNn
from deepstack.nets.next_round_value import NextRoundValue
from deepstack.settings import Players

HC = ct.HAND_COUNT
RESULTS = []


def check(name, ok, extra=""):
    RESULTS.append(ok)
    print(("  PASS " if ok else "  FAIL ") + name + (("  " + extra) if extra else ""))
    return ok


def reldiff(got, ref):
    scale = float(ref.abs().max())
    return float((got - ref).abs().max()) / (scale if scale > 1.0 else 1.0)


def reference_solve(board, p1_range, p2_range, pot, nrv):
    node = Node()
    node.board = ct.canonicalize_board(board)
    node.street = settings.FLOP
    node.current_player = Players.P2
    node.bets = [pot, pot]
    node.num_actions_this_round = 0
    rs = Resolving(force_hand_level=True)
    rs.resolve_first_node(node, p1_range.clone(), p2_range.clone(),
                          nn_value=nrv, bet_sizing=BetSizing([1.0]))
    return rs.get_root_cfv_both_players()


def main():
    from deepstack.datagen.batched_flop_solver import batched_flop_solve
    from deepstack.datagen.batched_flop_gen import canonical_flops

    flops = canonical_flops()
    keys = {ct.board_to_key(b) for b in flops}
    check('1755 suit-isomorphic canonical flops',
          len(flops) == 1755 and len(keys) == 1755,
          f'got {len(flops)} boards / {len(keys)} unique')

    torch.manual_seed(11)
    board = ct.canonicalize_board(ct.string_to_board('AsKh7d'))
    N = 3
    pot = 1000

    rg = RangeGenerator()
    rg.set_board(board)
    rr = torch.zeros(2, N, HC, dtype=settings.dtype, device=settings.device)
    rg.generate_range(rr[0])
    rg.generate_range(rr[1])

    print('loading turn net + NextRoundValue init...')
    t0 = time.time()
    turn_nn = ValueNn(settings.TURN)
    nrv = NextRoundValue(turn_nn, board)
    print(f'  setup {time.time()-t0:.0f}s')

    t0 = time.time()
    got = batched_flop_solve(board, [rr[0, i] for i in range(N)],
                             [rr[1, i] for i in range(N)], pot, turn_nn,
                             iters=ITERS, skip=SKIP)
    print(f'== batched flop solve: {time.time()-t0:.0f}s ==')
    check('batched output shape', tuple(got.shape) == (N, 2, HC))
    check('batched output finite', bool(torch.isfinite(got).all()))

    print('== reference solves ==')
    worst = 0.0
    for i in range(N):
        t0 = time.time()
        ref = reference_solve(board, rr[0, i], rr[1, i], pot, nrv)
        d = reldiff(got[i].cpu(), ref.cpu())
        worst = max(worst, d)
        print(f'  situation {i}: reference {time.time()-t0:.0f}s reldiff={d:.2e}')
    check('N=3 flop batched == single (same board/pot)', worst < 1e-4,
          f'worst reldiff={worst:.2e}')

    # Zero-sum sanity: sum_h r1*v1 + sum_h r2*v2 ~ 0 relative to pot scale.
    zs = 0.0
    for i in range(N):
        zs = max(zs, abs(float((rr[0, i] * got[i, 0]).sum()
                               + (rr[1, i] * got[i, 1]).sum())))
    check('root values zero-sum', zs < 0.01 * pot, f'max |sum|={zs:.2f}')

    n_pass = sum(RESULTS)
    print(f'\n{n_pass}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
