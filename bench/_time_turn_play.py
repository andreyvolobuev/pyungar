"""Measure wall-clock of a TURN re-solve: play config vs data-gen config.
Unbuffered, prints each result the moment it finishes (fastest first)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

TURN = settings.TURN
settings.cfr_iters[TURN] = 1000
settings.cfr_skip_iters[TURN] = 500

def time_solve(board, pot, fhl):
    p1 = ct.get_uniform_range(board).to(settings.device)
    p2 = ct.get_uniform_range(board).to(settings.device)
    n = Node(); n.board = ct.canonicalize_board(board); n.street = TURN
    n.current_player = Players.P2; n.bets = [int(pot), int(pot)]; n.num_actions_this_round = 0
    res = Resolving(force_hand_level=fhl)
    t0 = time.time()
    res.resolve_first_node(n, p1.clone(), p2.clone(), bet_sizing=BetSizing([1.0]))
    _ = res.get_root_cfv_both_players()
    return time.time() - t0

board = torch.tensor([0, 8, 25, 29], dtype=torch.long)
print(f"device={settings.device}, turn iters=1000, uniform (widest) ranges\n", flush=True)
# fastest first: medium pot bucketed, then small pot bucketed, then hand-level
for pot, fhl, tag in [(6000, False, 'pot=6000 PLAY  (river bucketed)'),
                      (200,  False, 'pot=200  PLAY  (river bucketed)'),
                      (6000, True,  'pot=6000 DATAGEN (hand-level) '),
                      (200,  True,  'pot=200  DATAGEN (hand-level) ')]:
    dt = time_solve(board, pot, fhl)
    print(f"  {tag}: {dt:8.2f} s", flush=True)
