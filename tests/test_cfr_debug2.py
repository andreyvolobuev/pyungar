#!/usr/bin/env python3
"""Debug: compare iteration 1 output in detail to find where divergence starts."""

import sys
import os

os.environ['DEEPSTACK_DEVICE'] = 'cpu'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import ctypes
import numpy as np

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players, NodeType
from deepstack.cards.range_generator import RangeGenerator
from deepstack.solver.tree_builder import Node, PokerTreeBuilder
from deepstack.solver.lookahead import Lookahead

from deepstack.native.cfr_bridge import (FlattenedTree, CCFRParams, _lib)

HC = card_tools.HAND_COUNT


def make_case():
    torch.manual_seed(42)
    board = torch.tensor([0, 4, 8, 12], dtype=torch.long)
    board = card_tools.canonicalize_board(board)
    rg = RangeGenerator()
    rg.set_board(board)
    ranges = torch.zeros(2, HC, dtype=settings.dtype, device=settings.device)
    rg.generate_range(ranges[:1])
    rg.generate_range(ranges[1:])
    return board, ranges[0], ranges[1]


def build_la(board, p1, p2, pot=200):
    node = Node()
    node.board = board.clone()
    node.street = settings.TURN
    node.current_player = Players.P2
    node.bets = [pot, pot]
    node.num_actions_this_round = 0
    builder = PokerTreeBuilder()
    tree = builder.build_tree(node, limit_to_street=False)
    la = Lookahead(force_hand_level=True, linear_averaging=False, use_native=False)
    la.build_lookahead(tree)
    la.tree.ranges[0].copy_(p1)
    la.tree.ranges[1].copy_(p2)
    return la


def run_py_one_iter(la):
    """Run exactly 1 Python CFR iteration."""
    forward_order = la._forward_order
    backward_order = la._backward_order
    term_groups = la._terminal_groups

    for node in forward_order:
        if node.terminal or len(node.children) == 0:
            continue
        if node.current_player == Players.chance:
            for child in node.children:
                torch.mul(node.ranges[0], child._hand_mask, out=child.ranges[0])
                torch.mul(node.ranges[1], child._hand_mask, out=child.ranges[1])
            continue
        torch.clamp(node.regrets, min=1e-9, out=node._pos_regrets)
        regret_sum = node._pos_regrets.sum(dim=0, keepdim=True)
        torch.div(node._pos_regrets, regret_sum, out=node.strategy)
        acting = node.current_player - 1
        opponent = 1 - acting
        for i, child in enumerate(node.children):
            child.ranges[opponent].copy_(node.ranges[opponent])
            torch.mul(node.ranges[acting], node.strategy[i], out=child.ranges[acting])

    for group in term_groups:
        nodes_g = group['nodes']
        r0, r1 = group['r0'], group['r1']
        c0, c1 = group['c0'], group['c1']
        for i, nd in enumerate(nodes_g):
            r0[i].copy_(nd.ranges[0])
            r1[i].copy_(nd.ranges[1])
        torch.mm(r0, group['matrix'], out=c1)
        torch.mm(r1, group['matrix'], out=c0)
        if group['node_type'] == NodeType.terminal_fold:
            fp = group['folding_player']
            if fp == 0: c0.mul_(-1)
            else: c1.mul_(-1)
        c0.mul_(group['pot_sizes'])
        c1.mul_(group['pot_sizes'])
        for i, nd in enumerate(nodes_g):
            nd.cfvs[0].copy_(c0[i])
            nd.cfvs[1].copy_(c1[i])

    for node in backward_order:
        if node.terminal or len(node.children) == 0:
            continue
        node.cfvs.zero_()
        if node.current_player == Players.chance:
            denom = getattr(node, '_chance_denom', None)
            for child in node.children:
                node.cfvs.add_(child.cfvs)
            if denom is None:
                node.cfvs.div_(max(len(node.children), 1))
            else:
                node.cfvs.div_(denom.unsqueeze(0))
            continue
        acting = node.current_player - 1
        opponent = 1 - acting
        for i, child in enumerate(node.children):
            torch.mul(node.strategy[i], child.cfvs[acting], out=node._temp)
            node.cfvs[acting].add_(node._temp)
            node.cfvs[opponent].add_(child.cfvs[opponent])
        if node.regrets is not None:
            for i, child in enumerate(node.children):
                node.regrets[i].add_(child.cfvs[acting])
                node.regrets[i].sub_(node.cfvs[acting])
            node.regrets.clamp_(min=0)


def snapshot_all_nodes(la):
    """Snapshot cfvs, ranges, regrets for all nodes from Python tree.

    Uses the same DFS order as FlattenedTree._assign_ids to ensure
    node indices match.
    """
    snap = {}
    node_list = []
    def _collect(node):
        nid = len(node_list)
        node_list.append(node)
        snap[nid] = {
            'cfvs': node.cfvs.clone().cpu().numpy() if hasattr(node, 'cfvs') and node.cfvs is not None else None,
            'ranges': node.ranges.clone().cpu().numpy() if hasattr(node, 'ranges') and node.ranges is not None else None,
            'regrets': node.regrets.clone().cpu().numpy() if hasattr(node, 'regrets') and node.regrets is not None else None,
        }
        for child in node.children:
            _collect(child)
    _collect(la.tree)
    return snap


def snapshot_c(flat):
    """Snapshot state from C flat arrays."""
    N = flat.num_nodes
    snap = {}
    for i in range(N):
        cfvs = flat.cfvs[i * 2 * HC:(i + 1) * 2 * HC].reshape(2, HC).copy()
        ranges = flat.ranges[i * 2 * HC:(i + 1) * 2 * HC].reshape(2, HC).copy()
        na = flat.num_actions_arr[i]
        off = flat.action_offset_arr[i]
        if na > 0:
            regrets = flat.regrets[off * HC:(off + na) * HC].reshape(na, HC).copy()
        else:
            regrets = None
        snap[i] = {'cfvs': cfvs, 'ranges': ranges, 'regrets': regrets}
    return snap


def compare_snapshots(py_snap, c_snap, label=''):
    """Compare two snapshots and report differences."""
    max_cfv_diff = 0.0
    max_range_diff = 0.0
    max_reg_diff = 0.0
    worst_cfv_node = -1
    worst_range_node = -1

    for i in py_snap:
        if py_snap[i]['cfvs'] is not None and c_snap[i]['cfvs'] is not None:
            d = np.abs(py_snap[i]['cfvs'] - c_snap[i]['cfvs']).max()
            if d > max_cfv_diff:
                max_cfv_diff = d
                worst_cfv_node = i
        if py_snap[i]['ranges'] is not None and c_snap[i]['ranges'] is not None:
            d = np.abs(py_snap[i]['ranges'] - c_snap[i]['ranges']).max()
            if d > max_range_diff:
                max_range_diff = d
                worst_range_node = i
        if py_snap[i]['regrets'] is not None and c_snap[i]['regrets'] is not None:
            d = np.abs(py_snap[i]['regrets'] - c_snap[i]['regrets']).max()
            max_reg_diff = max(max_reg_diff, d)

    print(f'  {label}: cfv_max={max_cfv_diff:.2e} (node {worst_cfv_node}), '
          f'range_max={max_range_diff:.2e} (node {worst_range_node}), '
          f'reg_max={max_reg_diff:.2e}')
    return max_cfv_diff


def main():
    board, p1, p2 = make_case()
    pot = 200
    print(f'Board: {board.tolist()}, Pot: {pot}')

    # Build Python lookahead
    la_py = build_la(board, p1.clone(), p2.clone(), pot)
    print(f'Nodes: {len(la_py._forward_order)}')

    # Build C counterpart
    la_c = build_la(board, p1.clone(), p2.clone(), pot)
    flat = FlattenedTree(la_c)
    flat.set_initial_ranges(la_c.tree.ranges[0], la_c.tree.ranges[1])
    c_tree = flat.build_c_tree()

    c_params = CCFRParams()
    c_params.num_iters = 1  # Will be overridden by manual stepping
    c_params.skip_iters = 99999
    c_params.linear_averaging = 0
    c_params.root_node = flat.root_id

    _lib.cfr_alloc_scratch(ctypes.byref(c_tree))

    # Compare initial state
    py_snap = snapshot_all_nodes(la_py)
    c_snap = snapshot_c(flat)
    compare_snapshots(py_snap, c_snap, 'Initial')

    # Run iterations one at a time
    for it in range(1, 6):
        run_py_one_iter(la_py)
        _lib.cfr_iteration(ctypes.byref(c_tree), ctypes.byref(c_params), it)

        py_snap = snapshot_all_nodes(la_py)
        c_snap = snapshot_c(flat)
        d = compare_snapshots(py_snap, c_snap, f'Iter {it}')
        if d > 1e-2:
            # Find specific nodes with largest diff
            print(f'    Investigating worst nodes...')
            for i in py_snap:
                if py_snap[i]['cfvs'] is not None and c_snap[i]['cfvs'] is not None:
                    dd = np.abs(py_snap[i]['cfvs'] - c_snap[i]['cfvs']).max()
                    if dd > 1e-3:
                        ntype = flat.node_type[i]
                        tname = ['TERM', 'CHANCE', 'DECISION'][ntype]
                        print(f'      Node {i} ({tname}): cfv_diff={dd:.2e}')
                        if ntype == 2:  # Decision
                            rd = np.abs(py_snap[i]['regrets'] - c_snap[i]['regrets']).max() if py_snap[i]['regrets'] is not None else 0
                            print(f'        regret_diff={rd:.2e}')
            break

    _lib.cfr_free_scratch(ctypes.byref(c_tree))
    print('\nDone.')


if __name__ == '__main__':
    main()
