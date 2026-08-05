#!/usr/bin/env python3
"""Cross-validate cloud-box-generated turn samples.

Takes random rows from the box GPU chunks (turn_train_gpu_s1/s2_*.raw.pt) and
re-solves the EXACT stored inputs (board, pot, both ranges) with BOTH:
  - the Python solver  (Resolving, use_native=False)
  - the native C solver (Resolving, use_native=True)
then compares both to the STORED cfv (produced on the box via batched_solve).

Three-way agreement => the box samples are sound (two independent solvers agree
with the stored value). Run on a free machine (CPU):

  DEEPSTACK_DEVICE=cpu venv/bin/python verify_samples.py --n 3
"""
import os
import sys
import glob
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

HC = ct.HAND_COUNT
TURN = settings.TURN


def solve(board, p1, p2, pot, iters, skip, use_native):
    settings.cfr_iters[TURN] = iters
    settings.cfr_skip_iters[TURN] = skip
    n = Node()
    n.board = ct.canonicalize_board(board)
    n.street = TURN
    n.current_player = Players.P2
    n.bets = [int(pot), int(pot)]
    n.num_actions_this_round = 0
    res = Resolving(force_hand_level=True, use_native=use_native)
    res.resolve_first_node(n, p1.clone(), p2.clone(), bet_sizing=BetSizing([1.0]))
    return res.get_root_cfv_both_players().detach().to('cpu').float()  # [2, HC]


def board_str(board):
    try:
        return ct.board_to_string(board)
    except Exception:
        return str(board.tolist())


def report(tag, got, ref, pot):
    md = float((got - ref).abs().max())
    return f"  {tag}: max|Δ|={md:8.4f} chips  ({md / pot * 100:6.3f}% of pot)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--iters', type=int, default=settings.cfr_iters[TURN])
    ap.add_argument('--skip', type=int, default=settings.cfr_skip_iters[TURN])
    args = ap.parse_args()

    files = sorted(glob.glob('data/train_samples/turn_train_gpu_s[12]_*.raw.pt'))
    if not files:
        print('No box GPU samples (turn_train_gpu_s1/s2_*.raw.pt) found.')
        return
    random.seed()
    print(f"device={settings.device} | box files={len(files)} | "
          f"iters={args.iters} skip={args.skip} (production settings → must match stored)\n")

    for i in range(args.n):
        f = random.choice(files)
        d = torch.load(f, map_location='cpu')
        row = random.randint(0, len(d['pot']) - 1)
        board = d['board'][row].to(torch.long)
        pot = float(d['pot'][row])
        p1 = d['p1_range'][row].to(settings.device).float()
        p2 = d['p2_range'][row].to(settings.device).float()
        stored = torch.stack([d['p1_cfv'][row], d['p2_cfv'][row]]).cpu().float()  # [2, HC]

        print(f"=== sample {i + 1}/{args.n}: {os.path.basename(f)} row {row} | "
              f"board={board_str(board)} pot={pot:.0f} ===")
        bdev = board.to(settings.device)
        py = solve(bdev, p1, p2, pot, args.iters, args.skip, use_native=False)
        nat = solve(bdev, p1, p2, pot, args.iters, args.skip, use_native=True)
        print(f"  |stored cfv| max = {float(stored.abs().max()):.1f} chips")
        print(report("python  vs stored", py, stored, pot))
        print(report("native  vs stored", nat, stored, pot))
        print(report("native  vs python", nat, py, pot))
        print()


if __name__ == '__main__':
    main()
