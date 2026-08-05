#!/usr/bin/env python3
"""Debug test: compare Python and C CFR after a small number of iterations.

Helps pinpoint where the C extension diverges from Python.
"""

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

from deepstack.native.cfr_bridge import (FlattenedTree, CCFRTree, CCFRParams,
                                    _lib, _to_float_ptr, _to_int_ptr)

HC = card_tools.HAND_COUNT


def make_small_case():
    """Use a small pot for a compact tree."""
    torch.manual_seed(42)
    board = torch.tensor([0, 4, 8, 12], dtype=torch.long)
    board = card_tools.canonicalize_board(board)

    rg = RangeGenerator()
    rg.set_board(board)
    ranges = torch.zeros(2, HC, dtype=settings.dtype, device=settings.device)
    rg.generate_range(ranges[:1])
    rg.generate_range(ranges[1:])

    return board, ranges[0], ranges[1]


def build_lookahead(board, p1_range, p2_range, pot=200):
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
    la.tree.ranges[0].copy_(p1_range)
    la.tree.ranges[1].copy_(p2_range)

    return la


def verify_topology(la, flat):
    """Check that the flattened topology matches the Python tree."""
    py_nodes = la._forward_order
    print(f'\nTopology check:')
    print(f'  Python nodes: {len(py_nodes)}')
    print(f'  C nodes:      {flat.num_nodes}')
    assert len(py_nodes) == flat.num_nodes, 'Node count mismatch!'

    # Check node types
    for i, node in enumerate(flat._node_list):
        py_type = flat.node_type[i]
        nc = flat.num_children_arr[i]
        na = flat.num_actions_arr[i]
        py_nc = len(node.children)
        assert nc == py_nc, f'Node {i}: children mismatch ({nc} vs {py_nc})'

        if node.terminal:
            assert py_type == 0, f'Node {i}: should be terminal'
        elif node.current_player == Players.chance:
            assert py_type == 1, f'Node {i}: should be chance'
        else:
            assert py_type == 2, f'Node {i}: should be decision'
            assert na == py_nc, f'Node {i}: actions mismatch ({na} vs {py_nc})'

    # Check traversal orders
    py_fwd = [flat._node_map[id(n)] for n in la._forward_order]
    c_fwd = flat.forward_order.tolist()
    assert py_fwd == c_fwd, 'Forward order mismatch!'

    py_bwd = [flat._node_map[id(n)] for n in la._backward_order]
    c_bwd = flat.backward_order.tolist()
    assert py_bwd == c_bwd, 'Backward order mismatch!'

    # Check terminal groups
    py_groups = la._terminal_groups
    print(f'  Terminal groups: Python={len(py_groups)}, C={len(flat._c_terminal_groups)}')
    assert len(py_groups) == len(flat._c_terminal_groups)

    for gi, (py_g, c_g) in enumerate(zip(py_groups, flat._c_terminal_groups)):
        py_n = len(py_g['nodes'])
        c_n = c_g.num_nodes
        assert py_n == c_n, f'Group {gi}: node count mismatch ({py_n} vs {c_n})'

        # Check matrix
        py_mat = py_g['matrix'].cpu().numpy()
        c_mat = np.ctypeslib.as_array(c_g.matrix, shape=(HC * HC,)).reshape(HC, HC)
        mat_diff = np.abs(py_mat - c_mat).max()
        assert mat_diff < 1e-6, f'Group {gi}: matrix diff={mat_diff}'

    print('  All topology checks passed!')


def run_python_iterations(la, n_iters):
    """Run n_iters of Python CFR and return root state."""
    street = la.tree.street
    skip_iters = settings.cfr_skip_iters[street]
    forward_order = la._forward_order
    backward_order = la._backward_order
    term_groups = la._terminal_groups

    for it in range(1, n_iters + 1):
        # Forward pass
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

        # Terminal eval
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
                if fp == 0:
                    c0.mul_(-1)
                else:
                    c1.mul_(-1)
            c0.mul_(group['pot_sizes'])
            c1.mul_(group['pot_sizes'])
            for i, nd in enumerate(nodes_g):
                nd.cfvs[0].copy_(c0[i])
                nd.cfvs[1].copy_(c1[i])

        # Backward pass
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

    return {
        'root_cfvs': la.tree.cfvs.clone(),
        'root_regrets': la.tree.regrets.clone() if la.tree.regrets is not None else None,
        'root_strategy': la.tree.strategy.clone() if la.tree.strategy is not None else None,
    }


def run_c_iterations(la, n_iters):
    """Run n_iters of C CFR and return root state."""
    flat = FlattenedTree(la)
    flat.set_initial_ranges(la.tree.ranges[0], la.tree.ranges[1])
    c_tree = flat.build_c_tree()

    # Set params with big skip_iters so we don't accumulate averages
    c_params = CCFRParams()
    c_params.num_iters = n_iters
    c_params.skip_iters = n_iters + 1  # Don't accumulate
    c_params.linear_averaging = 0
    c_params.root_node = flat.root_id

    _lib.cfr_alloc_scratch(ctypes.byref(c_tree))
    try:
        _lib.cfr_solve(ctypes.byref(c_tree), ctypes.byref(c_params))
    finally:
        _lib.cfr_free_scratch(ctypes.byref(c_tree))

    root = flat.root_id
    cfvs = flat.cfvs[root * 2 * HC:(root + 1) * 2 * HC].reshape(2, HC)

    na = flat.num_actions_arr[root]
    off = flat.action_offset_arr[root]
    regrets = flat.regrets[off * HC:(off + na) * HC].reshape(na, HC)
    strategy = flat.strategy[off * HC:(off + na) * HC].reshape(na, HC)

    return {
        'root_cfvs': torch.from_numpy(cfvs.copy()),
        'root_regrets': torch.from_numpy(regrets.copy()),
        'root_strategy': torch.from_numpy(strategy.copy()),
    }


def main():
    board, p1, p2 = make_small_case()
    pot = 200  # Small pot for compact tree
    print(f'Board: {board.tolist()}, Pot: {pot}')

    # Build two independent lookaheads with same inputs
    la_py = build_lookahead(board, p1.clone(), p2.clone(), pot)
    la_c = build_lookahead(board, p1.clone(), p2.clone(), pot)

    print(f'Tree: {len(la_py._forward_order)} nodes')

    # Verify topology
    flat = FlattenedTree(la_c)
    verify_topology(la_c, flat)

    # Compare after 1, 5, 10, 50 iterations
    for n_iters in [1, 5, 10, 50]:
        # Rebuild from scratch each time
        la_py = build_lookahead(board, p1.clone(), p2.clone(), pot)
        la_c = build_lookahead(board, p1.clone(), p2.clone(), pot)

        py_state = run_python_iterations(la_py, n_iters)
        c_state = run_c_iterations(la_c, n_iters)

        cfv_diff = (py_state['root_cfvs'] - c_state['root_cfvs']).abs()
        max_cfv = cfv_diff.max().item()
        mean_cfv = cfv_diff.mean().item()

        reg_diff = (py_state['root_regrets'] - c_state['root_regrets']).abs()
        max_reg = reg_diff.max().item()

        strat_diff = (py_state['root_strategy'] - c_state['root_strategy']).abs()
        max_strat = strat_diff.max().item()

        status = 'OK' if max_cfv < 1e-3 else 'DIFF'
        print(f'  After {n_iters:3d} iters: cfv_max={max_cfv:.2e}, '
              f'reg_max={max_reg:.2e}, strat_max={max_strat:.2e}  [{status}]')

    print('\nDone.')


if __name__ == '__main__':
    main()
