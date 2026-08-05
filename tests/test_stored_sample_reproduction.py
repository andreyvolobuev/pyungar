#!/usr/bin/env python3
"""Ground-truth anchor: the native solver (CFR_GPU=0) must reproduce stored
data-generation samples BIT-FOR-BIT.

Every committed optimization of the CPU solver path (compaction, loop
fusion...) is required to be IEEE-neutral: same values in the same
summation order. Stored raw samples were solved by earlier builds, so
re-solving their exact inputs and comparing to the stored CFVs catches any
unintended numeric change — with zero tolerance. (The Metal path is
excluded: GPU summation order legitimately differs; its guard is
tests/test_gemm_equivalence.py.)

Skips when no raw turn samples exist (fresh checkout).

Usage:
    cd deepstack_nlhe
    python tests/test_stored_sample_reproduction.py [--rows 2]
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
os.environ['CFR_GPU'] = '0'

import torch

from deepstack.cards import card_tools
from deepstack import settings
from deepstack.solver.bet_sizing import BetSizing
from deepstack.solver.resolving import Resolving
from deepstack.settings import Players
from deepstack.solver.tree_builder import Node


def solve(board, p1, p2, pot):
    node = Node()
    node.board = card_tools.canonicalize_board(board)
    node.street = settings.TURN
    node.current_player = Players.P2
    node.bets = [int(pot), int(pot)]
    node.num_actions_this_round = 0
    r = Resolving(force_hand_level=True, use_native=True)
    r.resolve_first_node(node, p1.clone(), p2.clone(),
                         bet_sizing=BetSizing([1.0]))
    return r.get_root_cfv_both_players().detach().cpu().float()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=int, default=2)
    args = ap.parse_args()

    files = [f for f in glob.glob('data/train_samples/turn_train_*.raw.pt')
             if '_gpu_' not in f]
    if not files:
        print('SKIP: no laptop raw turn samples found')
        sys.exit(0)
    files.sort(key=os.path.getmtime)
    d = torch.load(files[-1], map_location='cpu', weights_only=True)

    pots = d['pot']
    rows = list({int(pots.argmax()), int((pots - 3000).abs().argmin())})[:args.rows]
    print(f'file: {os.path.basename(files[-1])}  rows={rows}')

    worst = 0.0
    for row in rows:
        board = d['board'][row].to(torch.long)
        pot = float(d['pot'][row])
        stored = torch.stack([d['p1_cfv'][row], d['p2_cfv'][row]]).float()
        got = solve(board, d['p1_range'][row].float(),
                    d['p2_range'][row].float(), pot)
        md = float((got - stored).abs().max())
        worst = max(worst, md)
        print(f'  row {row} (pot={pot:.0f}): max|native - stored| = {md} chips')

    assert worst == 0.0, (
        f'CPU solver no longer reproduces stored samples bit-for-bit '
        f'(max diff {worst} chips) — an "exact" optimization changed the '
        f'summation order or the math.')
    print('ALL PASS (bit-identical)')
