"""Profile a single TURN play-config resolve to locate the time sink."""
import os, sys, time, cProfile, pstats, io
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
POT = int(os.environ.get('POT', '6000'))

board = torch.tensor([0, 8, 25, 29], dtype=torch.long)
p1 = ct.get_uniform_range(board).to(settings.device)
p2 = ct.get_uniform_range(board).to(settings.device)
n = Node(); n.board = ct.canonicalize_board(board); n.street = TURN
n.current_player = Players.P2; n.bets = [POT, POT]; n.num_actions_this_round = 0
res = Resolving(force_hand_level=False)

pr = cProfile.Profile()
t0 = time.time()
pr.enable()
res.resolve_first_node(n, p1.clone(), p2.clone(), bet_sizing=BetSizing([1.0]))
_ = res.get_root_cfv_both_players()
pr.disable()
dt = time.time() - t0

s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('tottime')
ps.print_stats(18)
print(f"device={settings.device}  pot={POT}  total={dt:.2f}s\n", flush=True)
print(s.getvalue(), flush=True)
