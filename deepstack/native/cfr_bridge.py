"""Python bridge to the C CFR solver.

Flattens the Lookahead tree into contiguous arrays, calls the C library,
and copies results back to the tree nodes.

Usage:
    from deepstack.native.cfr_bridge import solve_native
    # After lookahead.build_lookahead(tree):
    solve_native(lookahead)
"""

import os
import ctypes
import numpy as np
import torch
from typing import Optional

from deepstack import settings
from deepstack.settings import NodeType, Players

HC = 1326

# Load the shared library (platform-aware)
import sys as _sys
_LIB_DIR = os.path.dirname(__file__)
if _sys.platform == 'darwin':
    _LIB_PATH = os.path.join(_LIB_DIR, 'libcfr.dylib')
else:
    _LIB_PATH = os.path.join(_LIB_DIR, 'libcfr.so')

if not os.path.exists(_LIB_PATH):
    raise ImportError(
        f'C library not found at {_LIB_PATH}. Build it:\n'
        f'  bash deepstack/native/build.sh              # with GPU offload\n'
        f'  CFR_METAL=0 bash deepstack/native/build.sh  # CPU only (macOS)\n'
        f'CFR_GPU=0 disables the GPU at runtime without rebuilding.')

_lib = ctypes.CDLL(_LIB_PATH)


# ----------------------------------------------------------------
# C struct definitions in ctypes
# ----------------------------------------------------------------

class CTerminalGroup(ctypes.Structure):
    _fields_ = [
        ('num_nodes', ctypes.c_int),
        ('node_indices', ctypes.POINTER(ctypes.c_int)),
        ('matrix', ctypes.POINTER(ctypes.c_float)),
        ('pot_sizes', ctypes.POINTER(ctypes.c_float)),
        ('is_fold', ctypes.c_int),
        ('folding_player', ctypes.c_int),
        ('r0', ctypes.POINTER(ctypes.c_float)),
        ('r1', ctypes.POINTER(ctypes.c_float)),
        ('c0', ctypes.POINTER(ctypes.c_float)),
        ('c1', ctypes.POINTER(ctypes.c_float)),
        ('valid_mask', ctypes.POINTER(ctypes.c_float)),  # all groups (board-valid hands)
        # valid-hand compaction (filled by cfr_alloc_scratch; zero-init here)
        ('num_valid', ctypes.c_int),
        ('valid_idx', ctypes.POINTER(ctypes.c_int)),
        ('packed_matrix', ctypes.POINTER(ctypes.c_float)),
        ('r01p', ctypes.POINTER(ctypes.c_float)),
        ('c01p', ctypes.POINTER(ctypes.c_float)),
        ('gpu', ctypes.c_int),
    ]


class CCFRTree(ctypes.Structure):
    _fields_ = [
        ('num_nodes', ctypes.c_int),
        ('hand_count', ctypes.c_int),

        ('node_type', ctypes.POINTER(ctypes.c_int)),
        ('current_player', ctypes.POINTER(ctypes.c_int)),
        ('num_children', ctypes.POINTER(ctypes.c_int)),
        ('first_child_offset', ctypes.POINTER(ctypes.c_int)),
        ('children_list', ctypes.POINTER(ctypes.c_int)),
        ('total_edges', ctypes.c_int),

        ('num_actions', ctypes.POINTER(ctypes.c_int)),
        ('action_offset', ctypes.POINTER(ctypes.c_int)),
        ('total_action_slots', ctypes.c_int),

        ('hand_masks', ctypes.POINTER(ctypes.c_float)),
        ('chance_denom', ctypes.POINTER(ctypes.c_float)),
        ('total_chance_edges', ctypes.c_int),

        ('forward_order', ctypes.POINTER(ctypes.c_int)),
        ('backward_order', ctypes.POINTER(ctypes.c_int)),
        ('forward_count', ctypes.c_int),
        ('backward_count', ctypes.c_int),

        ('num_terminal_groups', ctypes.c_int),
        ('terminal_groups', ctypes.POINTER(CTerminalGroup)),

        ('ranges', ctypes.POINTER(ctypes.c_float)),
        ('cfvs', ctypes.POINTER(ctypes.c_float)),
        ('avg_cfvs', ctypes.POINTER(ctypes.c_float)),

        ('regrets', ctypes.POINTER(ctypes.c_float)),
        ('strategy', ctypes.POINTER(ctypes.c_float)),
        ('avg_strategy', ctypes.POINTER(ctypes.c_float)),
        ('pos_regrets', ctypes.POINTER(ctypes.c_float)),
        ('temp', ctypes.POINTER(ctypes.c_float)),

        ('avg_weight', ctypes.c_float),
    ]


class CCFRParams(ctypes.Structure):
    _fields_ = [
        ('num_iters', ctypes.c_int),
        ('skip_iters', ctypes.c_int),
        ('linear_averaging', ctypes.c_int),
        ('root_node', ctypes.c_int),
        # CFR-D gadget (play-time resolve only; 0/NULL for resolve_first_node)
        ('use_gadget', ctypes.c_int),
        ('gadget_player', ctypes.c_int),
        ('gadget_terminate', ctypes.POINTER(ctypes.c_float)),
        ('gadget_mask', ctypes.POINTER(ctypes.c_float)),
        # Opponent-range warm-start (0=none, 1=aggressive, 2=conservative)
        ('warm_mode', ctypes.c_int),
        ('warm_b', ctypes.c_float),
        ('gadget_warm_range', ctypes.POINTER(ctypes.c_float)),
        ('gadget_warm_init', ctypes.POINTER(ctypes.c_float)),
    ]


# C function signatures
_lib.cfr_solve.argtypes = [ctypes.POINTER(CCFRTree), ctypes.POINTER(CCFRParams)]
_lib.cfr_solve.restype = None
_lib.cfr_alloc_scratch.argtypes = [ctypes.POINTER(CCFRTree)]
_lib.cfr_alloc_scratch.restype = None
_lib.cfr_free_scratch.argtypes = [ctypes.POINTER(CCFRTree)]
_lib.cfr_free_scratch.restype = None


# ----------------------------------------------------------------
# Tree flattening
# ----------------------------------------------------------------

def _to_int_ptr(arr):
    """Convert numpy int32 array to ctypes int pointer."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _to_float_ptr(arr):
    """Convert numpy float32 array to ctypes float pointer."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _aligned_zeros_f32(n_floats, align=16384):
    """Zeroed float32 array whose data pointer is page-aligned.

    Metal's newBufferWithBytesNoCopy can only wrap 16KB-page-aligned memory;
    the GPU gathers ranges from / scatters CFVs into these arrays zero-copy.
    The oversized backing buffer stays alive via the returned view's .base.
    """
    raw = np.zeros(n_floats * 4 + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + n_floats * 4].view(np.float32)


class FlattenedTree:
    """Holds the flattened tree data and manages memory lifetime.

    All numpy arrays are kept alive as attributes to prevent GC.
    """

    def __init__(self, lookahead):
        """Flatten a Lookahead object's tree into C-compatible arrays.

        Args:
            lookahead: a Lookahead object after build_lookahead() has been called.
        """
        self.lookahead = lookahead
        tree = lookahead.tree

        # Assign integer IDs to all nodes (DFS order)
        self._node_map = {}
        self._node_list = []
        self._assign_ids(tree)

        N = len(self._node_list)
        self.num_nodes = N

        # Per-node metadata
        self.node_type = np.zeros(N, dtype=np.int32)
        self.current_player = np.zeros(N, dtype=np.int32)
        self.num_children_arr = np.zeros(N, dtype=np.int32)
        self.num_actions_arr = np.zeros(N, dtype=np.int32)
        self.action_offset_arr = np.zeros(N, dtype=np.int32)

        # Collect children lists and other data.
        # hand_masks are stored for ALL edges (same indexing as children_list).
        # Non-chance edges get dummy masks (never read by C code).
        children_list = []
        first_child_offset = np.zeros(N, dtype=np.int32)
        hand_masks_list = []
        chance_denom = np.zeros(N * HC, dtype=np.float32)

        action_slot = 0
        dummy_mask = np.ones(HC, dtype=np.float32)

        for i, node in enumerate(self._node_list):
            nc = len(node.children)
            self.num_children_arr[i] = nc
            first_child_offset[i] = len(children_list)

            if node.terminal:
                self.node_type[i] = 0  # NODE_TERMINAL
            elif node.current_player == Players.chance:
                self.node_type[i] = 1  # NODE_CHANCE
                # Store chance denominator
                denom = getattr(node, '_chance_denom', None)
                if denom is not None:
                    d = denom.cpu().numpy().astype(np.float32)
                    chance_denom[i * HC:(i + 1) * HC] = d
                else:
                    chance_denom[i * HC:(i + 1) * HC] = max(nc, 1)

                # Store children and their hand masks
                for child in node.children:
                    child_id = self._node_map[id(child)]
                    children_list.append(child_id)
                    mask = getattr(child, '_hand_mask', None)
                    if mask is not None:
                        hand_masks_list.append(mask.cpu().numpy().astype(np.float32))
                    else:
                        hand_masks_list.append(dummy_mask.copy())
            else:
                # Decision node
                self.node_type[i] = 2  # NODE_DECISION
                self.current_player[i] = node.current_player - 1  # Convert P1=1,P2=2 → 0,1
                na = nc
                self.num_actions_arr[i] = na
                self.action_offset_arr[i] = action_slot
                action_slot += na

                for child in node.children:
                    child_id = self._node_map[id(child)]
                    children_list.append(child_id)
                    hand_masks_list.append(dummy_mask.copy())  # dummy, never read

        self.total_action_slots = action_slot

        # Flatten arrays
        if children_list:
            self.children_list = np.array(children_list, dtype=np.int32)
        else:
            self.children_list = np.zeros(1, dtype=np.int32)
        self.first_child_offset = first_child_offset

        if hand_masks_list:
            self.hand_masks = np.concatenate(hand_masks_list).astype(np.float32)
        else:
            self.hand_masks = np.zeros(HC, dtype=np.float32)
        self.chance_denom = chance_denom

        # Traversal orders
        fwd = [self._node_map[id(n)] for n in lookahead._forward_order]
        bwd = [self._node_map[id(n)] for n in lookahead._backward_order]
        self.forward_order = np.array(fwd, dtype=np.int32)
        self.backward_order = np.array(bwd, dtype=np.int32)

        # Terminal groups
        self._build_terminal_groups(lookahead._terminal_groups)

        # State arrays. ranges/cfvs are page-aligned so the Metal offload can
        # wrap them zero-copy (GPU gather/scatter kernels); harmless otherwise.
        self.ranges = _aligned_zeros_f32(N * 2 * HC)
        self.cfvs = _aligned_zeros_f32(N * 2 * HC)
        self.avg_cfvs = np.zeros(N * 2 * HC, dtype=np.float32)
        self.regrets = np.zeros(max(action_slot * HC, 1), dtype=np.float32)
        self.strategy = np.zeros(max(action_slot * HC, 1), dtype=np.float32)
        self.avg_strategy = np.zeros(max(action_slot * HC, 1), dtype=np.float32)
        self.pos_regrets = np.zeros(max(action_slot * HC, 1), dtype=np.float32)

        # Find root node ID
        self.root_id = self._node_map[id(tree)]

    def _assign_ids(self, node):
        """DFS traversal to assign integer IDs."""
        nid = len(self._node_list)
        self._node_map[id(node)] = nid
        self._node_list.append(node)
        for child in node.children:
            self._assign_ids(child)

    def _build_terminal_groups(self, py_groups):
        """Convert Python terminal groups to C-compatible format."""
        self._c_terminal_groups = []
        self._tg_arrays = []  # Keep references alive

        for grp in py_groups:
            nodes = grp['nodes']
            n = len(nodes)
            node_indices = np.array([self._node_map[id(nd)] for nd in nodes],
                                    dtype=np.int32)
            matrix = grp['matrix'].cpu().numpy().astype(np.float32).copy()
            pot_sizes_tensor = grp['pot_sizes']  # (n, 1) tensor
            pot_sizes = pot_sizes_tensor.squeeze(1).cpu().numpy().astype(np.float32).copy()

            is_fold = 1 if grp['node_type'] == NodeType.terminal_fold else 0
            fp = grp['folding_player'] if is_fold else 0

            ctg = CTerminalGroup()
            ctg.num_nodes = n
            ctg.node_indices = _to_int_ptr(node_indices)
            ctg.matrix = _to_float_ptr(matrix)
            ctg.pot_sizes = _to_float_ptr(pot_sizes)
            ctg.is_fold = is_fold
            ctg.folding_player = fp
            ctg.r0 = None
            ctg.r1 = None
            ctg.c0 = None
            ctg.c1 = None
            if is_fold:
                # Board-valid hands = non-zero rows of the fold (non-collision)
                # matrix. Lets the C solver replace the O(HC^2) fold matmul with
                # an O(HC) reduction (see fold_reduce_row in cfr_solver.c).
                valid_np = (matrix.sum(axis=1) > 0).astype(np.float32).copy()
            else:
                # Call matrices are antisymmetric — a valid row can SUM to
                # zero — so detect blocked hands via the absolute row sum. The
                # C solver packs the group's GEMM down to these valid hands.
                valid_np = (np.abs(matrix).sum(axis=1) > 0).astype(np.float32).copy()
            ctg.valid_mask = _to_float_ptr(valid_np)

            self._c_terminal_groups.append(ctg)
            self._tg_arrays.append((node_indices, matrix, pot_sizes, valid_np))

        self.terminal_groups_array = (CTerminalGroup * len(self._c_terminal_groups))(
            *self._c_terminal_groups)

    def set_initial_ranges(self, player_range: torch.Tensor,
                           opponent_range: torch.Tensor):
        """Copy initial ranges into the flat arrays."""
        root = self.root_id
        pr = player_range.cpu().numpy().astype(np.float32)
        opp = opponent_range.cpu().numpy().astype(np.float32)
        self.ranges[root * 2 * HC: root * 2 * HC + HC] = pr
        self.ranges[root * 2 * HC + HC: root * 2 * HC + 2 * HC] = opp

    def build_c_tree(self) -> CCFRTree:
        """Build the CCFRTree struct from flattened data."""
        ct = CCFRTree()
        ct.num_nodes = self.num_nodes
        ct.hand_count = HC

        ct.node_type = _to_int_ptr(self.node_type)
        ct.current_player = _to_int_ptr(self.current_player)
        ct.num_children = _to_int_ptr(self.num_children_arr)
        ct.first_child_offset = _to_int_ptr(self.first_child_offset)
        ct.children_list = _to_int_ptr(self.children_list)
        ct.total_edges = len(self.children_list)

        ct.num_actions = _to_int_ptr(self.num_actions_arr)
        ct.action_offset = _to_int_ptr(self.action_offset_arr)
        ct.total_action_slots = self.total_action_slots

        ct.hand_masks = _to_float_ptr(self.hand_masks)
        ct.chance_denom = _to_float_ptr(self.chance_denom)
        ct.total_chance_edges = len(self.hand_masks) // HC if len(self.hand_masks) >= HC else 0

        ct.forward_order = _to_int_ptr(self.forward_order)
        ct.backward_order = _to_int_ptr(self.backward_order)
        ct.forward_count = len(self.forward_order)
        ct.backward_count = len(self.backward_order)

        ct.num_terminal_groups = len(self._c_terminal_groups)
        ct.terminal_groups = ctypes.cast(
            self.terminal_groups_array,
            ctypes.POINTER(CTerminalGroup))

        ct.ranges = _to_float_ptr(self.ranges)
        ct.cfvs = _to_float_ptr(self.cfvs)
        ct.avg_cfvs = _to_float_ptr(self.avg_cfvs)
        ct.regrets = _to_float_ptr(self.regrets)
        ct.strategy = _to_float_ptr(self.strategy)
        ct.avg_strategy = _to_float_ptr(self.avg_strategy)
        ct.pos_regrets = _to_float_ptr(self.pos_regrets)
        ct.temp = None
        ct.avg_weight = 0.0

        return ct

    def copy_results_to_tree(self):
        """Copy C results (avg_cfvs, avg_strategy) back to Python tree nodes."""
        tree = self.lookahead.tree
        root_id = self.root_id

        # Root ranges: the gadget rewrites the opponent root range each iteration
        # in the flat array. Copy both root ranges back so get_results() /
        # get_opponent_range() see the final opponent range (it becomes the
        # warm-start estimate for the next street). No-op without a gadget.
        rng = self.ranges[root_id * 2 * HC:(root_id + 1) * 2 * HC]
        tree.ranges[0].copy_(torch.from_numpy(rng[:HC].copy()).to(tree.ranges.device))
        tree.ranges[1].copy_(torch.from_numpy(rng[HC:].copy()).to(tree.ranges.device))

        # Root avg_cfvs
        acfv = self.avg_cfvs[root_id * 2 * HC:(root_id + 1) * 2 * HC]
        tree.avg_cfvs[0].copy_(torch.from_numpy(acfv[:HC]).to(tree.avg_cfvs.device))
        tree.avg_cfvs[1].copy_(torch.from_numpy(acfv[HC:]).to(tree.avg_cfvs.device))

        # Root avg_strategy
        if tree.avg_strategy is not None:
            na = self.num_actions_arr[root_id]
            off = self.action_offset_arr[root_id]
            for a in range(na):
                src = self.avg_strategy[(off + a) * HC:(off + a + 1) * HC]
                tree.avg_strategy[a].copy_(
                    torch.from_numpy(src).to(tree.avg_strategy.device))
            tree._avg_count = 1.0  # Mark as normalized

        # Children avg_cfvs
        for c, child in enumerate(tree.children):
            child_id = self._node_map[id(child)]
            acfv_c = self.avg_cfvs[child_id * 2 * HC:(child_id + 1) * 2 * HC]
            child.avg_cfvs[0].copy_(
                torch.from_numpy(acfv_c[:HC]).to(child.avg_cfvs.device))
            child.avg_cfvs[1].copy_(
                torch.from_numpy(acfv_c[HC:]).to(child.avg_cfvs.device))

            # Grandchildren (if child is chance)
            if child.current_player == Players.chance:
                for grandchild in child.children:
                    gc_id = self._node_map[id(grandchild)]
                    acfv_gc = self.avg_cfvs[gc_id * 2 * HC:(gc_id + 1) * 2 * HC]
                    grandchild.avg_cfvs[0].copy_(
                        torch.from_numpy(acfv_gc[:HC]).to(grandchild.avg_cfvs.device))
                    grandchild.avg_cfvs[1].copy_(
                        torch.from_numpy(acfv_gc[HC:]).to(grandchild.avg_cfvs.device))
            elif not child.terminal:
                # Boards behind the opponent's street-closing check/call
                # (mirrors accumulate_avg in cfr_solver.c).
                for gc in child.children:
                    if gc.current_player != Players.chance or gc.terminal:
                        continue
                    for board_node in gc.children:
                        b_id = self._node_map[id(board_node)]
                        acfv_b = self.avg_cfvs[b_id * 2 * HC:(b_id + 1) * 2 * HC]
                        board_node.avg_cfvs[0].copy_(
                            torch.from_numpy(acfv_b[:HC]).to(board_node.avg_cfvs.device))
                        board_node.avg_cfvs[1].copy_(
                            torch.from_numpy(acfv_b[HC:]).to(board_node.avg_cfvs.device))


def solve_native(lookahead) -> None:
    """Run the C CFR solver on a Lookahead object.

    Replaces Lookahead._compute(). Assumes:
    - lookahead.build_lookahead() has been called
    - lookahead.tree.ranges[0/1] already contain initial ranges

    After return, lookahead.tree.avg_cfvs, avg_strategy, and children
    avg_cfvs are populated with results.
    """
    tree = lookahead.tree
    street = tree.street

    # Flatten
    flat = FlattenedTree(lookahead)
    flat.set_initial_ranges(tree.ranges[0], tree.ranges[1])

    # Build C structs
    c_tree = flat.build_c_tree()
    c_params = CCFRParams()
    c_params.num_iters = settings.cfr_iters[street]
    c_params.skip_iters = settings.cfr_skip_iters[street]
    c_params.linear_averaging = 1 if lookahead._linear_averaging else 0
    c_params.root_node = flat.root_id

    # CFR-D gadget: marshal the opponent CFV bound + range mask so the C solver
    # rebuilds the opponent range each iteration (play-time resolve path).
    gadget = getattr(lookahead, 'gadget', None)
    _gadget_keep = []  # keep numpy arrays alive for the duration of the solve
    if gadget is not None:
        acting = int(tree.current_player) - 1     # 0 or 1
        opp = 1 - acting
        term = gadget.terminate_values.cpu().numpy().astype(np.float32).copy()
        mask = gadget.range_mask.cpu().numpy().astype(np.float32).copy()
        _gadget_keep += [term, mask]
        c_params.use_gadget = 1
        c_params.gadget_player = opp
        c_params.gadget_terminate = _to_float_ptr(term)
        c_params.gadget_mask = _to_float_ptr(mask)

        # Opponent-range warm-start (mirrors lookahead._compute()'s blends).
        warm_mode = getattr(lookahead, '_warm_start_mode', 'none')
        warm_range = getattr(lookahead, '_warm_start_range', None)
        if warm_range is not None and warm_mode in ('aggressive', 'conservative'):
            from deepstack.cards import card_tools
            b = float(settings.warm_start_b)
            wr = warm_range.to(settings.device)
            if warm_mode == 'aggressive':
                wr_np = wr.cpu().numpy().astype(np.float32).copy()
                _gadget_keep.append(wr_np)
                c_params.warm_mode = 1
                c_params.warm_b = b
                c_params.gadget_warm_range = _to_float_ptr(wr_np)
            else:  # conservative: seed gadget from b*warm + (1-b)*always_follow
                # In follow-through units "uniform" means "always follows" --
                # the all-ones mask over valid hands -- not a distribution
                # summing to 1. get_uniform_range is off by the valid-hand
                # count (same unit conflation as the bug this task removes
                # from the Python conservative branch in lookahead.py).
                always_follow = card_tools.get_possible_hand_indexes(tree.board).to(settings.device)
                blended = (b * wr + (1.0 - b) * always_follow).cpu().numpy().astype(np.float32).copy()
                _gadget_keep.append(blended)
                c_params.warm_mode = 2
                c_params.gadget_warm_init = _to_float_ptr(blended)
        else:
            c_params.warm_mode = 0
    else:
        c_params.use_gadget = 0

    # Allocate scratch and solve
    _lib.cfr_alloc_scratch(ctypes.byref(c_tree))
    try:
        _lib.cfr_solve(ctypes.byref(c_tree), ctypes.byref(c_params))
    finally:
        _lib.cfr_free_scratch(ctypes.byref(c_tree))

    # Copy results back
    flat.copy_results_to_tree()
