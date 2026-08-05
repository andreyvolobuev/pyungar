import threading

import torch
from typing import Optional, List
from collections import OrderedDict

from deepstack import settings
from deepstack.settings import NodeType, Players
from deepstack.cards import card_tools
from deepstack.buckets import bucketer
from deepstack.solver.terminal_equity import TerminalEquity
from deepstack.solver.tree_builder import Node

HC = card_tools.HAND_COUNT
BC = settings.bucket_count


# Try to import native C solver (optional — falls back to Python)
_NATIVE_AVAILABLE = False
try:
    from deepstack.native.cfr_bridge import solve_native as _solve_native
    _NATIVE_AVAILABLE = True
except ImportError:
    _solve_native = None


class _BucketTE:
    """Terminal equity in bucket space (BC×BC matrices).

    Same interface as TerminalEquity.tree_node_{call,fold}_value so
    the CFR loop can use node._te uniformly regardless of dimensionality.
    """

    def __init__(self, equity_matrix: torch.Tensor, fold_matrix: torch.Tensor):
        self.equity_matrix = equity_matrix
        self.fold_matrix = fold_matrix

    def tree_node_call_value(self, ranges: torch.Tensor,
                             result: torch.Tensor):
        torch.mm(ranges[0].unsqueeze(0), self.equity_matrix,
                 out=result[1].unsqueeze(0))
        torch.mm(ranges[1].unsqueeze(0), self.equity_matrix,
                 out=result[0].unsqueeze(0))

    def tree_node_fold_value(self, ranges: torch.Tensor,
                             result: torch.Tensor,
                             folding_player: int):
        torch.mm(ranges[0].unsqueeze(0), self.fold_matrix,
                 out=result[1].unsqueeze(0))
        torch.mm(ranges[1].unsqueeze(0), self.fold_matrix,
                 out=result[0].unsqueeze(0))
        result[folding_player].mul_(-1)


_LOOKAHEAD_BUCKET_CACHE: OrderedDict[tuple[int, ...], dict] = OrderedDict()
_LOOKAHEAD_BUCKET_TE_CACHE: OrderedDict[tuple[tuple[int, ...], int], _BucketTE] = OrderedDict()
# Concurrent solves (bot service) share these caches; entries are
# deterministic per key, so a coarse lock around get/put is sufficient.
_CACHE_LOCK = threading.Lock()


def _bucket_cache_get(key):
    with _CACHE_LOCK:
        item = _LOOKAHEAD_BUCKET_CACHE.get(key)
        if item is not None:
            _LOOKAHEAD_BUCKET_CACHE.move_to_end(key)
        return item


def _bucket_cache_put(key, item):
    with _CACHE_LOCK:
        _LOOKAHEAD_BUCKET_CACHE[key] = item
        _LOOKAHEAD_BUCKET_CACHE.move_to_end(key)
        while len(_LOOKAHEAD_BUCKET_CACHE) > max(1, settings.lookahead_bucket_cache_max_size):
            _LOOKAHEAD_BUCKET_CACHE.popitem(last=False)


def _bucket_te_cache_get(key):
    with _CACHE_LOCK:
        item = _LOOKAHEAD_BUCKET_TE_CACHE.get(key)
        if item is not None:
            _LOOKAHEAD_BUCKET_TE_CACHE.move_to_end(key)
        return item


def _bucket_te_cache_put(key, item):
    with _CACHE_LOCK:
        _LOOKAHEAD_BUCKET_TE_CACHE[key] = item
        _LOOKAHEAD_BUCKET_TE_CACHE.move_to_end(key)
        while len(_LOOKAHEAD_BUCKET_TE_CACHE) > max(1, settings.lookahead_bucket_te_cache_max_size):
            _LOOKAHEAD_BUCKET_TE_CACHE.popitem(last=False)


def _to_follow_through_units(range_estimate: torch.Tensor,
                             board: Optional[torch.Tensor]) -> torch.Tensor:
    """Rescale a range DISTRIBUTION onto the gadget's per-hand scale.

    CFRDGadget.compute_opponent_range returns a per-hand follow-through
    PROBABILITY, so "no information" is 1.0 for every valid hand and the
    vector sums to the number of valid hands. The warm-start estimate arrives
    normalized as a distribution (sums to 1). Multiplying by the valid-hand
    count puts a uniform estimate at exactly 1.0 per hand; without it the
    estimate is ~1/1176 of the gadget's scale and blending silently discards
    it (Supplement, "Opponent range warm-start").
    """
    mask = card_tools.get_possible_hand_indexes(board)
    n_valid = mask.sum().clamp(min=1.0)
    return (range_estimate * n_valid).clamp(min=0.0, max=1.0) * mask


class Lookahead:
    """Depth-limited lookahead solver using CFR on a public tree.

    Runs CFR iterations on a pre-built tree to compute:
    - Average strategy at the root (for the acting player)
    - Counterfactual values for both players
    - Children CFVs (used for continual re-solving)

    When the tree spans turn→river, river nodes operate in bucket space
    (BC-dimensional) for efficiency — "bucketed river abstraction" from
    the paper.  Cross-street chance nodes handle the HC↔BC conversion.
    """

    def __init__(self, force_hand_level: bool = False,
                 linear_averaging: bool = False,
                 use_native: bool = False):
        self.tree: Optional[Node] = None
        self.nn_value = None
        self.final_nn_value = None
        self.gadget = None
        self._force_hand_level = force_hand_level
        self._linear_averaging = linear_averaging
        self._use_native = use_native and _NATIVE_AVAILABLE
        self._used_native = False  # set True when a solve actually ran in C

        self._forward_order: List[Node] = []
        self._backward_order: List[Node] = []
        self._board_te_map: dict = {}
        self._board_bucket_data: dict = {}
        self._cross_street_ids: set = set()

    def build_lookahead(self, tree: Node, nn_value=None, final_nn_value=None):
        self.tree = tree
        self.nn_value = nn_value
        self.final_nn_value = final_nn_value
        self._root_street = tree.street
        self._init_data(tree)
        if not self._force_hand_level:
            self._precompute_bucketing(tree)
        self._init_terminal_equities(tree)
        self._flatten_tree(tree)

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    def _init_data(self, node: Node, root_street: Optional[int] = None):
        """Allocate per-node CFR data structures.

        River nodes inside a turn tree use BC-dimensional tensors
        (bucketed abstraction); all other nodes use HC-dimensional.
        """
        if root_street is None:
            root_street = self._root_street

        bucketed = (not self._force_hand_level
                    and node.street > root_street
                    and node.street == settings.RIVER)
        node._bucketed = bucketed
        dim = BC if bucketed else HC
        node._dim = dim

        node.cfvs = torch.zeros(2, dim, dtype=settings.dtype,
                                device=settings.device)
        node.avg_cfvs = torch.zeros(2, dim, dtype=settings.dtype,
                                    device=settings.device)
        node.ranges = torch.zeros(2, dim, dtype=settings.dtype,
                                  device=settings.device)
        node._temp = torch.zeros(dim, dtype=settings.dtype,
                                 device=settings.device)

        if (not node.terminal
                and node.current_player != Players.chance
                and len(node.children) > 0):
            na = len(node.children)
            node.strategy = torch.zeros(na, dim, dtype=settings.dtype,
                                        device=settings.device)
            node.avg_strategy = torch.zeros(na, dim, dtype=settings.dtype,
                                            device=settings.device)
            node.regrets = torch.zeros(na, dim, dtype=settings.dtype,
                                       device=settings.device)
            node._pos_regrets = torch.zeros(na, dim, dtype=settings.dtype,
                                            device=settings.device)
            node._avg_count = 0
        else:
            node.strategy = None
            node.avg_strategy = None
            node.regrets = None
            node._pos_regrets = None

        for child in node.children:
            self._init_data(child, root_street=root_street)

    def _precompute_bucketing(self, root: Node):
        """Compute bucket assignments for each unique board used by
        bucketed nodes.  Stored in ``_board_bucket_data[board_key]``."""
        self._board_bucket_data = {}

        def _collect(node: Node):
            if (node._bucketed and node.board is not None
                    and node.board.numel() > 0):
                node.board = card_tools.canonicalize_board(node.board)
                bk = card_tools.board_to_key(node.board)
                cached = _bucket_cache_get(bk)
                if cached is None:
                    bkts = bucketer.compute_buckets(node.board)
                    cached = {
                        'bucket_idx': bkts.clamp(min=0).to(torch.long).to(settings.device),
                        'valid_mask': (bkts >= 0).to(settings.dtype).to(settings.device),
                    }
                    _bucket_cache_put(bk, cached)
                self._board_bucket_data[bk] = cached
                node._board_key = bk
            for child in node.children:
                _collect(child)

        _collect(root)

    def _init_terminal_equities(self, root: Node):
        """Precompute terminal equity for each unique board.

        Non-bucketed terminal nodes get a card-level TerminalEquity
        (HC×HC).  Bucketed terminal nodes get a _BucketTE (BC×BC).
        """
        self._board_te_map = {}

        def _assign(node: Node):
            if node.terminal:
                board = node.board
                if board is not None and board.numel() > 0:
                    board = card_tools.canonicalize_board(board)
                    bk = card_tools.board_to_key(board)
                else:
                    bk = ()

                te_key = (bk, node._bucketed)
                if te_key not in self._board_te_map:
                    if node._bucketed:
                        cached_bucket_te = _bucket_te_cache_get(te_key)
                        if cached_bucket_te is None:
                            bd = self._board_bucket_data[bk]
                            cached_bucket_te = self._build_bucket_te(
                                board, bd['bucket_idx'], bd['valid_mask'])
                            _bucket_te_cache_put(te_key, cached_bucket_te)
                        self._board_te_map[te_key] = cached_bucket_te
                    else:
                        te = TerminalEquity()
                        b = board if board is not None and board.numel() > 0 \
                            else torch.tensor([], dtype=torch.long)
                        te.set_board(b)
                        self._board_te_map[te_key] = te

                node._te = self._board_te_map[te_key]

            for child in node.children:
                _assign(child)

        _assign(root)

    def _build_bucket_te(self, board: torch.Tensor,
                         bucket_idx: torch.Tensor,
                         valid_mask: torch.Tensor) -> _BucketTE:
        """Build bucket-space terminal equity (BC×BC).

        bucket_eq[b1, b2] = (1/(|b1|·|b2|)) Σ_{h1∈b1, h2∈b2} card_eq[h1, h2]

        Pair mean on both axes: the CFR loop computes bucket_range @ M and
        broadcasts the resulting bucket value to every member hand of b2,
        which is only consistent with M being the per-pair average.
        """
        board = card_tools.canonicalize_board(board)
        card_te = TerminalEquity()
        card_te.set_board(board)

        idx_col = bucket_idx.unsqueeze(0).expand(HC, -1)  # (HC, HC)
        idx_row = bucket_idx.unsqueeze(1).expand(-1, BC)   # (HC, BC)

        count = torch.zeros(BC, dtype=settings.dtype, device=settings.device)
        count.scatter_add_(0, bucket_idx, valid_mask)
        count.clamp_(min=1)

        def _convert(card_matrix: torch.Tensor) -> torch.Tensor:
            tmp = torch.zeros(HC, BC, dtype=settings.dtype,
                              device=settings.device)
            tmp.scatter_add_(1, idx_col, card_matrix)
            out = torch.zeros(BC, BC, dtype=settings.dtype,
                              device=settings.device)
            out.scatter_add_(0, idx_row, tmp)
            out.div_(count.unsqueeze(1))
            out.div_(count.unsqueeze(0))
            return out

        return _BucketTE(_convert(card_te.equity_matrix),
                         _convert(card_te.fold_matrix))

    def _compute_chance_denominator(self, node: Node) -> torch.Tensor:
        """Number of chance outcomes compatible with BOTH players' hands.

        P(next board | h1, h2) = 1 / C(unseen - 4, draw): both players' hole
        cards are excluded from the deck. Boards blocked by either hand
        contribute zero to the summed child values (terminal matrices and
        range masks zero them out), so dividing the sum by this constant
        yields the exact conditional expectation. It must match the all-in
        terminal equity normalization (terminal_equity.py averages the turn
        all-in over 48 rivers / 44) — a per-own-hand count (46) would value
        the identical showdown differently via chance vs. via all-in call.
        """
        denom = torch.zeros(node._dim, dtype=settings.dtype, device=settings.device)
        if len(node.children) == 0:
            return denom

        board_size = node.board.numel() if node.board is not None else 0
        compatible = card_tools.compatible_board_count(board_size)
        denom.fill_(float(max(compatible, 1)))
        return denom

    def _flatten_tree(self, root: Node):
        """Pre-compute DFS traversal orders, detect cross-street chance
        nodes, and group terminal nodes for batched evaluation."""
        self._forward_order = []
        self._backward_order = []
        self._depth_limited_nodes = []
        self._cross_street_ids = set()

        term_map: dict = {}

        def _dfs(node):
            self._forward_order.append(node)
            if (not node.terminal
                    and node.current_player == Players.chance
                    and len(node.children) == 0):
                self._depth_limited_nodes.append(node)
            if (not node.terminal
                    and node.current_player == Players.chance
                    and len(node.children) > 0
                    and not node._bucketed
                    and node.children[0]._bucketed):
                self._cross_street_ids.add(id(node))

            if (not node.terminal
                    and node.current_player == Players.chance
                    and len(node.children) > 0):
                node._chance_denom = self._compute_chance_denominator(node)
                if id(node) not in self._cross_street_ids:
                    for child in node.children:
                        child._hand_mask = card_tools.get_possible_hand_indexes(
                            child.board)

            if node.terminal and hasattr(node, '_te'):
                te_id = id(node._te)
                if node.node_type == NodeType.terminal_fold:
                    fp = node.parent.current_player - 1
                    key = (te_id, NodeType.terminal_fold, fp)
                else:
                    key = (te_id, NodeType.terminal_call, -1)
                if key not in term_map:
                    term_map[key] = {
                        'te': node._te, 'node_type': node.node_type,
                        'folding_player': key[2], 'nodes': [],
                    }
                term_map[key]['nodes'].append(node)

            for child in node.children:
                _dfs(child)
            self._backward_order.append(node)

        _dfs(root)

        self._terminal_groups = []
        for group in term_map.values():
            nodes = group['nodes']
            n = len(nodes)
            dim = nodes[0]._dim
            te = group['te']
            matrix = (te.fold_matrix if group['node_type'] == NodeType.terminal_fold
                      else te.equity_matrix)
            pot_sizes = torch.tensor(
                [min(nd.bets) for nd in nodes],
                dtype=settings.dtype, device=settings.device).unsqueeze(1)
            self._terminal_groups.append({
                'nodes': nodes, 'matrix': matrix,
                'node_type': group['node_type'],
                'folding_player': group['folding_player'],
                'pot_sizes': pot_sizes,
                'r0': torch.zeros(n, dim, dtype=settings.dtype,
                                  device=settings.device),
                'r1': torch.zeros(n, dim, dtype=settings.dtype,
                                  device=settings.device),
                'c0': torch.zeros(n, dim, dtype=settings.dtype,
                                  device=settings.device),
                'c1': torch.zeros(n, dim, dtype=settings.dtype,
                                  device=settings.device),
            })

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def resolve_first_node(self, player_range: torch.Tensor,
                           opponent_range: torch.Tensor):
        self.gadget = None
        self._used_native = False
        self.tree.ranges[0].copy_(player_range)
        self.tree.ranges[1].copy_(opponent_range)
        if self._use_native and self.gadget is None and self.nn_value is None:
            _solve_native(self)
            self._used_native = True
        else:
            self._compute()

    def resolve(self, player_range: torch.Tensor,
                opponent_cfvs: torch.Tensor,
                warm_start_mode: str = 'none',
                warm_start_range: Optional[torch.Tensor] = None):
        from deepstack.solver.cfrd_gadget import CFRDGadget
        self.gadget = CFRDGadget(self.tree.board, player_range, opponent_cfvs)
        # ranges are indexed by PLAYER ID (0 = P1/SB, 1 = P2/BB), not by
        # acting role. The re-solving player is whoever acts at the root;
        # the gadget reconstructs the other slot each iteration.
        acting = self.tree.current_player - 1
        self.tree.ranges[acting].copy_(player_range)
        self.tree.ranges[1 - acting].zero_()
        self._warm_start_mode = warm_start_mode
        self._warm_start_range = warm_start_range
        self._used_native = False
        # Native (C) path: turn/river only (no NN at the boundary). The C solver
        # runs the CFR-D gadget and opponent-range warm-start internally.
        if (self._use_native and self.nn_value is None
                and self.final_nn_value is None):
            _solve_native(self)
            self._used_native = True
        else:
            self._compute()

    def get_results(self) -> dict:
        root = self.tree
        acting = root.current_player - 1
        opponent = 1 - acting

        out = {}
        out['strategy'] = root.avg_strategy.clone()
        out['achieved_cfvs'] = root.avg_cfvs[opponent].clone()

        children_cfvs = torch.zeros(len(root.children), HC,
                                    dtype=settings.dtype, device=settings.device)
        for i, child in enumerate(root.children):
            if child._bucketed:
                children_cfvs[i] = self._bucketed_to_card_cfvs(child, opponent)
            else:
                children_cfvs[i] = child.avg_cfvs[opponent]

        range_acting = root.ranges[acting]
        for i in range(len(root.children)):
            action_weight = (root.avg_strategy[i] * range_acting).sum()
            if action_weight > 1e-9:
                children_cfvs[i].div_(action_weight)

        out['children_cfvs'] = children_cfvs

        out['opponent_range'] = root.ranges[opponent].clone()

        if self.gadget is None:
            out['root_cfvs'] = root.avg_cfvs[acting].clone()
            out['root_cfvs_both_players'] = root.avg_cfvs.clone()
        else:
            out['root_cfvs'] = None
            out['root_cfvs_both_players'] = None

        return out

    def _bucketed_to_card_cfvs(self, node: Node, player: int) -> torch.Tensor:
        bd = self._board_bucket_data[node._board_key]
        bi = bd['bucket_idx']
        vm = bd['valid_mask']
        return node.avg_cfvs[player][bi] * vm

    def _chance_node_after_action(self, action_id: int):
        """Node holding the street-transition CFVs after a root action.

        Update rule (ii) needs values conditioned on the dealt card. If our
        action did not close the street, the observed street change means
        the opponent's check/call closed it — descend to the unique chance
        node their closing action leads to.
        """
        node = self.tree.children[action_id]
        if not node.terminal and node.current_player != Players.chance:
            chance_child = next(
                (c for c in node.children
                 if c.current_player == Players.chance and not c.terminal),
                None)
            if chance_child is not None:
                node = chance_child
        return node

    def export_chance_cfv(self, action_id: int):
        """Serializable street-transition CFV data for a root action, for the
        bot service's solved-first-node startup cache.

        Returns {'kind': 'static', 'values': (HC,)} when the transition CFVs
        are board-independent, {'kind': 'nn_table', 'pot': float,
        'cfvs': (board_count, BC)} for a depth-limited chance node (opponent's
        bucket-level values per next board), or None when this action's
        transition cannot be exported (terminal / in-tree chance children).
        """
        node = self._chance_node_after_action(action_id)
        opponent = 1 - (self.tree.current_player - 1)

        if node.terminal:
            return None
        if node.current_player != Players.chance:
            if node._bucketed:
                return {'kind': 'static',
                        'values': self._bucketed_to_card_cfvs(node, opponent)}
            return {'kind': 'static', 'values': node.avg_cfvs[opponent].clone()}
        if len(node.children) > 0:
            return None  # in-tree chance children (non-NN tree): not cached

        nn = self.final_nn_value if self.final_nn_value is not None else self.nn_value
        if nn is None or not hasattr(nn, 'get_accumulated_board_table'):
            return None
        return {
            'kind': 'nn_table',
            'pot': float(min(node.bets)),
            'cfvs': nn.get_accumulated_board_table(node._dl_batch_idx, opponent),
        }

    def get_chance_action_cfv(self, action_id: int, board: torch.Tensor) -> torch.Tensor:
        board = card_tools.canonicalize_board(board)
        node = self._chance_node_after_action(action_id)
        opponent = 1 - (self.tree.current_player - 1)

        if node.current_player != Players.chance:
            if node._bucketed:
                return self._bucketed_to_card_cfvs(node, opponent)
            return node.avg_cfvs[opponent].clone()

        if len(node.children) > 0:
            board_key = card_tools.board_to_key(board)
            for chance_child in node.children:
                child_board = card_tools.canonicalize_board(chance_child.board)
                if card_tools.board_to_key(child_board) == board_key:
                    if chance_child._bucketed:
                        values = self._bucketed_to_card_cfvs(chance_child, opponent)
                    else:
                        values = chance_child.avg_cfvs[opponent].clone()
                    # In-tree CFVs are scaled by our unnormalized reach
                    # (range * strategy(action) * board mask). Continual
                    # re-solving carries a NORMALIZED player range, so the
                    # bound must be per-unit-reach — same convention as the
                    # NN path (get_accumulated_value_on_board) and as
                    # get_results' children_cfvs.
                    acting = self.tree.current_player - 1
                    mask = card_tools.get_possible_hand_indexes(board)
                    weight = (self.tree.ranges[acting]
                              * self.tree.avg_strategy[action_id] * mask).sum()
                    if weight > 1e-9:
                        values = values / weight
                    return values
            raise ValueError(
                f'Chance board {board.tolist()} not found after action {action_id}')

        nn = self.final_nn_value if self.final_nn_value is not None else self.nn_value
        assert nn is not None and hasattr(nn, 'get_accumulated_value_on_board'), \
            "Depth-limited chance node requires a NextRoundValue NN"

        batch_idx = node._dl_batch_idx
        pot_size = float(min(node.bets))
        values = nn.get_accumulated_value_on_board(batch_idx, board)
        values.mul_(pot_size)
        return values[opponent].clone()

    # ------------------------------------------------------------------
    # Main CFR loop — iterative (no recursion)
    # ------------------------------------------------------------------
    def _compute(self):
        street = self.tree.street
        num_iters = settings.cfr_iters[street]
        skip_iters = settings.cfr_skip_iters[street]

        nn_value = self.nn_value
        forward_order = self._forward_order
        backward_order = self._backward_order
        dl_nodes = self._depth_limited_nodes
        cross_ids = self._cross_street_ids
        bbd = self._board_bucket_data
        term_groups = self._terminal_groups

        accum_nn = self.final_nn_value if self.final_nn_value is not None else nn_value
        if accum_nn is not None and hasattr(accum_nn, 'start_computation') and dl_nodes:
            nn_skip = 0 if self.final_nn_value is not None else skip_iters
            accum_nn.start_computation(nn_skip)
            for i, n in enumerate(dl_nodes):
                n._dl_batch_idx = i

        warm_mode = getattr(self, '_warm_start_mode', 'none')
        warm_range = getattr(self, '_warm_start_range', None)
        if warm_range is not None:
            warm_range = _to_follow_through_units(warm_range, self.tree.board)

        if warm_mode == 'conservative' and self.gadget is not None and warm_range is not None:
            b = settings.warm_start_b
            # "Uniform" in follow-through units is always-follow, not 1/N.
            always_follow = card_tools.get_possible_hand_indexes(self.tree.board)
            blended = (b * warm_range + (1 - b) * always_follow).clamp(max=1.0)
            self.gadget.set_warm_start_range(blended)

        for it in range(1, num_iters + 1):
            if self.gadget is not None:
                acting = self.tree.current_player - 1
                opponent = 1 - acting

                gadget_range = self.gadget.compute_opponent_range(
                    self.tree.cfvs[opponent], it)
                if (warm_mode == 'aggressive' and warm_range is not None):
                    b = settings.warm_start_b
                    opp_range = b * warm_range + (1 - b) * gadget_range
                    self.tree.ranges[1 - acting].copy_(opp_range)
                else:
                    self.tree.ranges[1 - acting].copy_(gadget_range)

            # --- Forward pass ---
            for node in forward_order:
                if node.terminal or len(node.children) == 0:
                    continue

                if node.current_player == Players.chance:
                    if id(node) in cross_ids:
                        # HC ranges → BC bucket ranges
                        for child in node.children:
                            bd = bbd[child._board_key]
                            bi = bd['bucket_idx']
                            vm = bd['valid_mask']
                            for p in range(2):
                                masked = node.ranges[p] * vm
                                child.ranges[p].zero_()
                                child.ranges[p].scatter_add_(0, bi, masked)
                    else:
                        for child in node.children:
                            torch.mul(node.ranges[0], child._hand_mask,
                                      out=child.ranges[0])
                            torch.mul(node.ranges[1], child._hand_mask,
                                      out=child.ranges[1])
                    continue

                torch.clamp(node.regrets, min=1e-9, out=node._pos_regrets)
                regret_sum = node._pos_regrets.sum(dim=0, keepdim=True)
                torch.div(node._pos_regrets, regret_sum, out=node.strategy)

                acting = node.current_player - 1
                opponent = 1 - acting

                for i, child in enumerate(node.children):
                    child.ranges[opponent].copy_(node.ranges[opponent])
                    torch.mul(node.ranges[acting], node.strategy[i],
                              out=child.ranges[acting])

            # --- Terminal evaluation (batched per TE group) ---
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

            # --- Depth-limited NN evaluation (batched) ---
            current_nn_value = nn_value
            if self.final_nn_value is not None and it > skip_iters:
                current_nn_value = self.final_nn_value

            if current_nn_value is not None and dl_nodes:
                dl_ranges = torch.stack([n.ranges for n in dl_nodes])
                dl_pots = torch.tensor(
                    [min(n.bets) for n in dl_nodes],
                    dtype=settings.dtype, device=settings.device)
                dl_cfvs = current_nn_value.get_value_batch(dl_ranges, dl_pots)
                for i, node in enumerate(dl_nodes):
                    node.cfvs.copy_(dl_cfvs[i])
                    node.cfvs.mul_(min(node.bets))
            elif dl_nodes:
                for node in dl_nodes:
                    node.cfvs.zero_()

            # --- Backward pass + regret update ---
            for node in backward_order:
                if node.terminal or len(node.children) == 0:
                    continue

                node.cfvs.zero_()

                if node.current_player == Players.chance:
                    denom = getattr(node, '_chance_denom', None)
                    if id(node) in cross_ids:
                        # BC bucket CFVs → HC card CFVs, then normalize by the
                        # number of compatible public outcomes for each hand.
                        for child in node.children:
                            bd = bbd[child._board_key]
                            bi = bd['bucket_idx']
                            vm = bd['valid_mask']
                            for p in range(2):
                                node.cfvs[p].add_(child.cfvs[p][bi] * vm)
                    else:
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
                    torch.mul(node.strategy[i], child.cfvs[acting],
                              out=node._temp)
                    node.cfvs[acting].add_(node._temp)
                    node.cfvs[opponent].add_(child.cfvs[opponent])

                # Regret update (CFR+)
                if node.regrets is not None:
                    for i, child in enumerate(node.children):
                        node.regrets[i].add_(child.cfvs[acting])
                        node.regrets[i].sub_(node.cfvs[acting])
                    node.regrets.clamp_(min=0)

            # --- Average accumulation (root + immediate children only) ---
            if it > skip_iters:
                w = float(it - skip_iters) if self._linear_averaging else 1.0
                root = self.tree
                if (root.current_player != Players.chance
                        and root.avg_strategy is not None):
                    root.avg_strategy.add_(root.strategy, alpha=w)
                    root._avg_count += w

                root.avg_cfvs.add_(root.cfvs, alpha=w)
                for child in root.children:
                    child.avg_cfvs.add_(child.cfvs, alpha=w)
                    if child.current_player == Players.chance:
                        for grandchild in child.children:
                            grandchild.avg_cfvs.add_(grandchild.cfvs, alpha=w)
                    elif not child.terminal:
                        # Street can also close on the OPPONENT's check/call
                        # after our action; continual re-solving then needs
                        # per-board CFVs at [our action -> their close ->
                        # chance card] (update rule (ii) of the paper).
                        for gc in child.children:
                            if gc.current_player == Players.chance:
                                for board_node in gc.children:
                                    board_node.avg_cfvs.add_(
                                        board_node.cfvs, alpha=w)

        self._normalize_avg()

    def _normalize_avg(self):
        street = self.tree.street
        num_avg = settings.cfr_iters[street] - settings.cfr_skip_iters[street]
        if num_avg <= 0:
            return

        if self._linear_averaging:
            total_weight = num_avg * (num_avg + 1) / 2.0
        else:
            total_weight = float(num_avg)

        root = self.tree
        if root.avg_strategy is not None and root._avg_count > 0:
            strat_sum = root.avg_strategy.sum(dim=0, keepdim=True)
            strat_sum = strat_sum.clamp(min=1e-9)
            root.avg_strategy.div_(strat_sum)

        root.avg_cfvs.div_(total_weight)
        for child in root.children:
            child.avg_cfvs.div_(total_weight)
            if child.current_player == Players.chance:
                for grandchild in child.children:
                    grandchild.avg_cfvs.div_(total_weight)
            elif not child.terminal:
                for gc in child.children:
                    if gc.current_player == Players.chance:
                        for board_node in gc.children:
                            board_node.avg_cfvs.div_(total_weight)

