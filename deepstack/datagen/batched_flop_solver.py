"""Batched depth-limited FLOP solver — N situations (same board, same pot,
different ranges) solved in one vectorised pass.

Counterpart of batched_solver.py (exact turn solver) for the flop: the tree
is depth-limited at the flop->turn street boundary, where the trained turn
network (via NextRoundValue) supplies counterfactual values every iteration,
exactly as the reference Lookahead does during flop data generation.

Batching strategy differs from the turn solver: there the tree topology was
shared across DIFFERENT boards; here the expensive per-board setup
(NextRoundValue init, flop all-in terminal equity) is shared by solving many
range-pairs on ONE board. All per-node matrices are therefore shared across
the batch — only ranges/values/regrets carry a batch dimension.

Correctness contract: for every situation i, batched_flop_solve(...)[i]
equals the single-situation solve (Resolving + NextRoundValue) to float
tolerance. Oracle test: test_batched_flop_solver.py.

No CUDA graphs: the NN call inside each iteration keeps the loop eager.
"""

import torch

from deepstack import settings
from deepstack.cards import card_tools as ct
from deepstack.settings import NodeType, Players
from deepstack.solver.tree_builder import PokerTreeBuilder, Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.solver.lookahead import Lookahead
from deepstack.nets.next_round_value import NextRoundValue

HC = ct.HAND_COUNT


def _build_lookahead(board, pot, nrv):
    root = Node()
    root.board = ct.canonicalize_board(board)
    root.street = settings.FLOP
    root.current_player = Players.P2
    root.bets = [pot, pot]
    root.num_actions_this_round = 0
    tree = PokerTreeBuilder().build_tree(root, limit_to_street=True,
                                         bet_sizing=BetSizing([1.0]))
    la = Lookahead(force_hand_level=True)
    la.build_lookahead(tree, nn_value=nrv)
    return la


def batched_flop_solve(board, p1_ranges, p2_ranges, pot, turn_nn,
                       iters=None, skip=None, nrv=None):
    """Solve N flop situations (shared board+pot) at once.

    Args:
        board: flop board (3 cards).
        p1_ranges, p2_ranges: lists of N (HC,) range tensors.
        pot: per-player committed chips at the street start.
        turn_nn: ValueNn for the turn (used at the street boundary).
        nrv: optional pre-built NextRoundValue for this board (else created;
             construction is cached per board process-wide).

    Returns [N, 2, HC] root CFVs in chips for both players.
    """
    dev, dt = settings.device, settings.dtype
    N = len(p1_ranges)
    if iters is None:
        iters = settings.cfr_iters[settings.FLOP]
    if skip is None:
        skip = settings.cfr_skip_iters[settings.FLOP]
    num_avg = iters - skip
    assert num_avg > 0, "need iters > skip"

    if nrv is None:
        nrv = NextRoundValue(turn_nn, board)

    la = _build_lookahead(board, pot, nrv)
    fo = la._forward_order
    M = len(fo)
    pos = {id(nd): k for k, nd in enumerate(fo)}

    is_term = [nd.terminal for nd in fo]
    is_decision = [(not nd.terminal and nd.current_player != Players.chance
                    and len(nd.children) > 0) for nd in fo]
    cur_player = [nd.current_player for nd in fo]
    child_pos = [[pos[id(c)] for c in nd.children] for nd in fo]
    bo_idx = [pos[id(nd)] for nd in la._backward_order]
    root_k = pos[id(la.tree)]

    # Depth-limited chance nodes (flop->turn boundary): NN evaluated each iter.
    dl_pos = [pos[id(nd)] for nd in la._depth_limited_nodes]
    dl_pots = torch.tensor([min(nd.bets) for nd in la._depth_limited_nodes],
                           dtype=dt, device=dev)
    K = len(dl_pos)
    dl_pots_flat = dl_pots.unsqueeze(1).expand(K, N).reshape(K * N)

    # Terminal groups: matrices/pots are SHARED across the batch (same board).
    G = []
    for g in la._terminal_groups:
        positions = [pos[id(nd)] for nd in g['nodes']]
        G.append({'pos': positions, 'type': g['node_type'],
                  'fp': g['folding_player'],
                  'pot': g['pot_sizes'].view(len(positions), 1, 1).to(dev),
                  'mat': g['matrix'].to(dev, dt)})

    # --- batched per-node state ---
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

    for it in range(1, iters + 1):
        # --- forward ---
        for k in range(M):
            if not is_decision[k]:
                continue
            torch.clamp(B_reg[k], min=1e-9, out=B_pos[k])
            ssum = B_pos[k].sum(dim=0, keepdim=True)
            torch.div(B_pos[k], ssum, out=B_strat[k])
            acting = cur_player[k] - 1
            opp = 1 - acting
            for i, cpos in enumerate(child_pos[k]):
                B_ranges[cpos][opp].copy_(B_ranges[k][opp])
                torch.mul(B_ranges[k][acting], B_strat[k][i],
                          out=B_ranges[cpos][acting])

        # --- terminal evaluation (shared matrix per group) ---
        for g in G:
            ps = g['pos']
            R0 = torch.stack([B_ranges[p][0] for p in ps], dim=0)  # [n,N,HC]
            R1 = torch.stack([B_ranges[p][1] for p in ps], dim=0)
            C1 = R0.reshape(-1, HC) @ g['mat']
            C0 = R1.reshape(-1, HC) @ g['mat']
            C1 = C1.view(len(ps), N, HC)
            C0 = C0.view(len(ps), N, HC)
            if g['type'] == NodeType.terminal_fold:
                if g['fp'] == 0:
                    C0 = C0.neg()
                else:
                    C1 = C1.neg()
            C0 = C0 * g['pot']
            C1 = C1 * g['pot']
            for j, p in enumerate(ps):
                B_cfvs[p][0].copy_(C0[j])
                B_cfvs[p][1].copy_(C1[j])

        # --- depth-limited NN evaluation (one batched call) ---
        if K > 0:
            dl_ranges = torch.stack([B_ranges[k] for k in dl_pos], dim=0)
            # [K, 2, N, HC] -> [K*N, 2, HC]
            dl_in = dl_ranges.permute(0, 2, 1, 3).reshape(K * N, 2, HC)
            dl_out = nrv.get_value_batch(dl_in, dl_pots_flat)  # [K*N, 2, HC]
            dl_out = dl_out.view(K, N, 2, HC).permute(0, 2, 1, 3)
            for j, k in enumerate(dl_pos):
                B_cfvs[k].copy_(dl_out[j])
                B_cfvs[k].mul_(dl_pots[j])

        # --- backward ---
        for k in bo_idx:
            if is_term[k] or len(child_pos[k]) == 0:
                continue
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

        if it > skip:
            B_avg.add_(B_cfvs[root_k])

    B_avg.div_(num_avg)
    return B_avg.permute(1, 0, 2).contiguous()
