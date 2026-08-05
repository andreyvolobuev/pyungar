"""Batched CFR+ solver — solves N situations (same pot/street, different boards
and ranges) in one vectorised pass on the GPU.

Correctness contract: for every situation i, batched_solve(...)[i] equals the
single-situation solver's CFVs (to float tolerance). Oracle = Resolving.

Three things make it fast and fit in GPU memory:
  - int8 terminal matrices ({-1,0,1}/{0,1} are exact in int8; fractional all-in
    equity stays fp32) -> ~5x less matrix memory, upcast to fp32 in the bmm.
  - incremental build (one tree at a time) -> never holds N fp32 trees at once,
    so N>=16 fits in 24GB.
  - CUDA graph capture/replay of one CFR iteration -> no per-kernel CPU dispatch
    (the tree's op sequence is identical every iteration; only values evolve).

Validated with TDD (test_batched_solver.py): river + turn, bit-identical on CPU.
"""
import os

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.settings import NodeType, Players
from deepstack.solver.tree_builder import PokerTreeBuilder, Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.solver.lookahead import Lookahead

HC = ct.HAND_COUNT


def _build_la(board, pot, street):
    root = Node()
    root.board = ct.canonicalize_board(board)
    root.street = street
    root.current_player = Players.P2
    root.bets = [pot, pot]
    root.num_actions_this_round = 0
    tree = PokerTreeBuilder().build_tree(root, limit_to_street=False,
                                         bet_sizing=BetSizing([1.0]))
    la = Lookahead(force_hand_level=True)
    la.build_lookahead(tree)
    return la


def batched_solve(boards, p1_ranges, p2_ranges, pot, street,
                  iters=None, skip=None):
    """Solve N situations at once. Returns [N, 2, HC] root CFVs (both players)."""
    import gc
    dev, dt = settings.device, settings.dtype
    N = len(boards)
    if iters is None:
        iters = settings.cfr_iters[street]
    if skip is None:
        skip = settings.cfr_skip_iters[street]
    num_avg = iters - skip
    assert num_avg > 0, "need iters > skip"

    def _free():
        gc.collect()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        elif dev.type == 'mps':
            torch.mps.empty_cache()

    # --- incremental build: one tree at a time (never hold all N fp32 trees) ---
    # Reference tree (s=0) defines the topology; bet sizing is board-independent
    # so all N trees are structurally identical. Per-situation matrices/masks are
    # copied into pre-allocated buffers, then each tree is freed.
    ref = _build_la(boards[0], pot, street)
    fo = ref._forward_order
    M = len(fo)
    pos0 = {id(nd): k for k, nd in enumerate(fo)}

    is_term = [nd.terminal for nd in fo]
    is_chance = [(not nd.terminal and nd.current_player == Players.chance
                  and len(nd.children) > 0) for nd in fo]
    is_decision = [(not nd.terminal and nd.current_player != Players.chance
                    and len(nd.children) > 0) for nd in fo]
    cur_player = [nd.current_player for nd in fo]
    child_pos = [[pos0[id(c)] for c in nd.children] for nd in fo]
    bo_idx = [pos0[id(nd)] for nd in ref._backward_order]
    root_k = pos0[id(ref.tree)]
    n_groups = len(ref._terminal_groups)

    # terminal-group metadata + pre-allocated per-situation matrices (fill s=0).
    G = []
    for gi, g0 in enumerate(ref._terminal_groups):
        positions = [pos0[id(nd)] for nd in g0['nodes']]
        n = len(positions)
        m0 = g0['matrix']
        gdt = torch.int8 if bool(torch.equal(m0.to(torch.int8).float(), m0)) \
            else torch.float32
        gmat = torch.zeros(N, HC, HC, dtype=gdt, device=dev)
        gmat[0].copy_(m0.to(gdt))
        G.append({'pos': positions, 'type': g0['node_type'],
                  'fp': g0['folding_player'],
                  'pot': g0['pot_sizes'].view(1, n, 1).to(dev), 'mats': gmat})

    # chance metadata + pre-allocated masks/denominators (fill s=0).
    CH = {}
    for k in range(M):
        if is_chance[k]:
            nd = fo[k]
            denom = torch.zeros(N, HC, dtype=dt, device=dev)
            denom[0].copy_(nd._chance_denom)
            masks = []
            for ch in nd.children:
                mk = torch.zeros(N, HC, dtype=dt, device=dev)
                mk[0].copy_(ch._hand_mask)
                masks.append(mk)
            CH[k] = {'denom': denom, 'masks': masks}

    del ref, fo, pos0
    _free()

    # fill situations 1..N-1, one tree at a time (verify topology alignment)
    for s in range(1, N):
        la = _build_la(boards[s], pot, street)
        assert len(la._forward_order) == M, "forward-order length mismatch"
        assert len(la._terminal_groups) == n_groups, "terminal-group count mismatch"
        fos = la._forward_order
        for k in range(M):
            assert (fos[k].terminal == is_term[k]
                    and fos[k].current_player == cur_player[k]
                    and len(fos[k].children) == len(child_pos[k])), \
                f"topology mismatch at node {k} (situation {s})"
        pos_s = {id(nd): k for k, nd in enumerate(fos)}
        for gi, g in enumerate(G):
            ps_s = sorted(pos_s[id(nd)] for nd in la._terminal_groups[gi]['nodes'])
            assert ps_s == sorted(g['pos']), f"group {gi} position mismatch (s={s})"
            g['mats'][s].copy_(la._terminal_groups[gi]['matrix'].to(g['mats'].dtype))
        for k, chd in CH.items():
            nd = fos[k]
            chd['denom'][s].copy_(nd._chance_denom)
            for j, mk in enumerate(chd['masks']):
                mk[s].copy_(nd.children[j]._hand_mask)
        del la, fos, pos_s
        _free()

    # --- batched per-node state (allocated after trees are freed) ---
    B_ranges = [torch.zeros(2, N, HC, dtype=dt, device=dev) for _ in range(M)]
    B_cfvs = [torch.zeros(2, N, HC, dtype=dt, device=dev) for _ in range(M)]
    B_reg, B_strat, B_pos = {}, {}, {}
    for k in range(M):
        if is_decision[k]:
            na = len(child_pos[k])
            B_reg[k] = torch.zeros(na, N, HC, dtype=dt, device=dev)
            B_strat[k] = torch.zeros(na, N, HC, dtype=dt, device=dev)
            B_pos[k] = torch.zeros(na, N, HC, dtype=dt, device=dev)
    B_avg = torch.zeros(2, N, HC, dtype=dt, device=dev)
    for s in range(N):
        B_ranges[root_k][0, s].copy_(p1_ranges[s].to(dev))
        B_ranges[root_k][1, s].copy_(p2_ranges[s].to(dev))

    # ----------------------------------------------------------------- CFR
    def _one_iteration():
        # --- forward ---
        for k in range(M):
            if is_decision[k]:
                torch.clamp(B_reg[k], min=1e-9, out=B_pos[k])
                ssum = B_pos[k].sum(dim=0, keepdim=True)
                torch.div(B_pos[k], ssum, out=B_strat[k])
                acting = cur_player[k] - 1
                opp = 1 - acting
                for i, cpos in enumerate(child_pos[k]):
                    B_ranges[cpos][opp].copy_(B_ranges[k][opp])
                    torch.mul(B_ranges[k][acting], B_strat[k][i],
                              out=B_ranges[cpos][acting])
            elif is_chance[k]:
                masks = CH[k]['masks']
                for j, cpos in enumerate(child_pos[k]):
                    torch.mul(B_ranges[k][0], masks[j], out=B_ranges[cpos][0])
                    torch.mul(B_ranges[k][1], masks[j], out=B_ranges[cpos][1])

        # --- terminal evaluation (batched bmm per group) ---
        for g in G:
            ps = g['pos']
            R0 = torch.stack([B_ranges[p][0] for p in ps], dim=1)  # [N,n,HC]
            R1 = torch.stack([B_ranges[p][1] for p in ps], dim=1)
            Mf = g['mats'].float()          # int8 -> fp32, exact; one group transient
            C1 = torch.bmm(R0, Mf)          # P0 range -> P1 value
            C0 = torch.bmm(R1, Mf)          # P1 range -> P0 value
            if g['type'] == NodeType.terminal_fold:
                if g['fp'] == 0:
                    C0 = C0.neg()
                else:
                    C1 = C1.neg()
            C0 = C0 * g['pot']
            C1 = C1 * g['pot']
            for kk, p in enumerate(ps):
                B_cfvs[p][0].copy_(C0[:, kk, :])
                B_cfvs[p][1].copy_(C1[:, kk, :])

        # --- backward ---
        for k in bo_idx:
            if is_term[k] or len(child_pos[k]) == 0:
                continue
            if is_chance[k]:
                B_cfvs[k].zero_()
                for cpos in child_pos[k]:
                    B_cfvs[k].add_(B_cfvs[cpos])
                B_cfvs[k].div_(CH[k]['denom'].unsqueeze(0))
            else:
                B_cfvs[k].zero_()
                acting = cur_player[k] - 1
                opp = 1 - acting
                for i, cpos in enumerate(child_pos[k]):
                    B_cfvs[k][acting].add_(B_strat[k][i] * B_cfvs[cpos][acting])
                    B_cfvs[k][opp].add_(B_cfvs[cpos][opp])
                for i, cpos in enumerate(child_pos[k]):
                    B_reg[k][i].add_(B_cfvs[cpos][acting])
                    B_reg[k][i].sub_(B_cfvs[k][acting])
                B_reg[k].clamp_(min=0)

    def _reset_regrets():
        for kk in B_reg:
            B_reg[kk].zero_()

    use_graph = (dev.type == 'cuda'
                 and os.environ.get('DEEPSTACK_NO_GRAPH') != '1')
    if use_graph:
        # Capture ONE iteration, replay it `iters` times (no per-kernel dispatch).
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                _one_iteration()
        torch.cuda.current_stream().wait_stream(warm)
        _reset_regrets()                     # undo warmup's regret accumulation
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _one_iteration()
        _reset_regrets()                     # undo the captured iteration
        B_avg.zero_()
        for it in range(1, iters + 1):
            graph.replay()
            if it > skip:
                B_avg.add_(B_cfvs[root_k])
    else:
        for it in range(1, iters + 1):
            _one_iteration()
            if it > skip:
                B_avg.add_(B_cfvs[root_k])

    B_avg.div_(num_avg)
    result = B_avg.permute(1, 0, 2).contiguous()   # [N, 2, HC] — independent copy

    # Free everything before returning. The CUDA graph holds a memory pool AND
    # (via the captured _one_iteration closure) references all the batched
    # buffers; if it isn't dropped here, each call leaks ~all its GPU memory and
    # the generation loop (one batched_solve per pot) OOMs after a few solves.
    if use_graph:
        del graph
    B_ranges.clear()
    B_cfvs.clear()
    B_reg.clear()
    B_strat.clear()
    B_pos.clear()
    G.clear()
    CH.clear()
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    elif dev.type == 'mps':
        torch.mps.empty_cache()
    return result
