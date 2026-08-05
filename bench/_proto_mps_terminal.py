"""Prototype: how fast is the TERMINAL pass (65% of solve) if vectorized on MPS?

Builds the real worst-case turn tree (pot=100, hand-level, matching native),
extracts the real terminal groups, then times ONE CFR-iteration worth of
terminal matmuls on CPU vs MPS. Compares to native C single-core: 65.8 ms/iter.
"""
import os, sys, time
sys.path.insert(0, os.path.abspath('.'))
import torch
from deepstack.cards import card_tools as ct
from deepstack import settings
from deepstack.solver.resolving import Resolving
from deepstack.solver.lookahead import Lookahead
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.settings import Players

HC = ct.HAND_COUNT
TURN = settings.TURN

# --- build the real worst-case turn lookahead (no solve) ---
board = torch.tensor([0, 8, 25, 29], dtype=torch.long)
n = Node(); n.board = ct.canonicalize_board(board); n.street = TURN
n.current_player = Players.P2; n.bets = [100, 100]; n.num_actions_this_round = 0
res = Resolving(force_hand_level=True)
res._create_lookahead_tree(n, bet_sizing=BetSizing([1.0]))
res.lookahead = Lookahead(force_hand_level=True)
res.lookahead.build_lookahead(res.lookahead_tree)
groups = res.lookahead._terminal_groups

n_groups = len(groups)
total_term_nodes = sum(len(g['nodes']) for g in groups)
flops = sum(2 * len(g['nodes']) * HC * HC for g in groups)
print(f"terminal groups={n_groups}, total terminal nodes={total_term_nodes}, "
      f"matmul FLOPs/iter={flops/1e9:.2f} G\n", flush=True)


def bench(dev_str, iters=200):
    dev = torch.device(dev_str)
    # pre-move matrices + alloc range/cfv buffers per group on device
    G = []
    for g in groups:
        nn = len(g['nodes'])
        M = g['matrix'].to(dev).float()
        r0 = torch.rand(nn, HC, device=dev); r1 = torch.rand(nn, HC, device=dev)
        c0 = torch.empty(nn, HC, device=dev); c1 = torch.empty(nn, HC, device=dev)
        G.append((r0, r1, M, c0, c1))
    sync = (lambda: torch.mps.synchronize()) if dev.type == 'mps' else (lambda: None)
    # warmup (MPS compiles kernels on first use)
    for _ in range(5):
        for r0, r1, M, c0, c1 in G:
            torch.mm(r0, M, out=c1); torch.mm(r1, M, out=c0)
    sync()
    t0 = time.time()
    for _ in range(iters):
        for r0, r1, M, c0, c1 in G:
            torch.mm(r0, M, out=c1); torch.mm(r1, M, out=c0)
    sync()
    dt = time.time() - t0
    return dt / iters * 1000.0  # ms/iter


for d in ['cpu', 'mps']:
    try:
        ms = bench(d)
        print(f"  {d:4s}: {ms:7.2f} ms/iter  →  1000 iters = {ms:.0f} ms = {ms/1000:.1f}s (terminal only)", flush=True)
    except Exception as e:
        print(f"  {d:4s}: FAILED {e}", flush=True)
print(f"\n  native C single-core (reference): 65.8 ms/iter = 65.8s for 1000 iters (terminal only)", flush=True)
