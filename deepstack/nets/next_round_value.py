"""Estimates counterfactual values at a street boundary using a neural network."""

import hashlib
import os
import threading

import torch
from collections import OrderedDict

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

HC = card_tools.HAND_COUNT
BC = settings.bucket_count
PLAYERS = settings.player_count

_NEXT_ROUND_CACHE: OrderedDict[tuple[int, ...], dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache


compatible_board_count = card_tools.compatible_board_count


def _cache_get(board_key):
    with _CACHE_LOCK:
        item = _NEXT_ROUND_CACHE.get(board_key)
        if item is not None:
            _NEXT_ROUND_CACHE.move_to_end(board_key)
        return item


def _cache_put(board_key, item):
    with _CACHE_LOCK:
        _NEXT_ROUND_CACHE[board_key] = item
        _NEXT_ROUND_CACHE.move_to_end(board_key)
        max_size = max(1, settings.next_round_value_cache_max_size)
        while len(_NEXT_ROUND_CACHE) > max_size:
            _NEXT_ROUND_CACHE.popitem(last=False)


# ---------------------------------------------------------------------------
# Disk persistence for expensive enumerations.
#
# Boundary bucketing depends only on the global bucket centroids (fingerprint
# checked on load), so every computed entry is written to data/cache/ and
# reloaded on later starts. Even the flop->turn boundary (49 next boards)
# costs ~14s to compute — 49 compute_buckets calls — vs ~0.1s to load.
# ---------------------------------------------------------------------------
_CACHE_FORMAT_VERSION = 1
_FP_CACHE: dict = {}


def _centroids_fingerprint(street):
    """SHA-256 of the street's persisted centroids, or None if absent."""
    if street not in _FP_CACHE:
        path = bucketer.centroids_path(street)
        if not os.path.exists(path):
            _FP_CACHE[street] = None
        else:
            with open(path, 'rb') as f:
                _FP_CACHE[street] = hashlib.sha256(f.read()).hexdigest()
    return _FP_CACHE[street]


def _next_board_street(next_boards: torch.Tensor):
    sizes = {3: settings.FLOP, 4: settings.TURN, 5: settings.RIVER}
    return sizes.get(next_boards.shape[1])


def _disk_cache_path(board_key) -> str:
    name = '-'.join(str(c) for c in board_key) if board_key else 'preflop'
    return os.path.join(settings.cache_directory, 'next_round', f'{name}.pt')


def _load_disk_cache(board_key):
    path = _disk_cache_path(board_key)
    if not os.path.exists(path):
        return None
    try:
        d = torch.load(path, weights_only=True)
    except Exception:
        return None
    if d.get('version') != _CACHE_FORMAT_VERSION or d.get('bucket_count') != BC:
        return None
    # The stored rows are ASSIGNMENTS, which only mean anything under the
    # scheme that produced them. Old payloads carry no scheme field; treat
    # them as 'global' (everything on disk before the field existed was).
    if d.get('bucket_scheme', 'global') != bucketer.current_scheme():
        return None
    street = _next_board_street(d['next_boards'])
    if d.get('centroids_fp') != _centroids_fingerprint(street):
        return None

    buckets = d['buckets']
    valid = buckets >= 0
    return {
        'next_boards': d['next_boards'],
        'board_count': int(d['next_boards'].shape[0]),
        '_bucket_idx': buckets.clamp(min=0).to(torch.long).to(settings.device),
        '_valid_mask': valid.to(settings.dtype).to(settings.device),
        '_weight': float(d['weight']),
    }


def _persist_disk_cache(board_key, entry):
    street = _next_board_street(entry['next_boards'])
    fingerprint = _centroids_fingerprint(street)
    if fingerprint is None:
        return
    buckets = torch.where(entry['_valid_mask'] > 0,
                          entry['_bucket_idx'],
                          torch.full_like(entry['_bucket_idx'], -1))
    payload = {
        'version': _CACHE_FORMAT_VERSION,
        'bucket_count': BC,
        'bucket_scheme': bucketer.current_scheme(),
        'centroids_fp': fingerprint,
        'next_boards': entry['next_boards'].cpu(),
        'buckets': buckets.to(torch.int16).cpu(),
        'weight': float(entry['_weight']),
    }
    path = _disk_cache_path(board_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f'{path}.tmp.{os.getpid()}'
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)  # atomic: parallel workers may race here


def get_boundary_bucketing(board: torch.Tensor) -> dict:
    """Street-boundary bucketing entry for a board: memory cache -> disk
    cache -> compute (persisting large enumerations). Model-independent."""
    board = card_tools.canonicalize_board(board)
    board_key = card_tools.board_to_key(board)

    entry = _cache_get(board_key)
    if entry is not None:
        return entry
    entry = _load_disk_cache(board_key)
    if entry is not None:
        _cache_put(board_key, entry)
        return entry

    next_boards = card_tools.get_next_round_boards(board)
    board_count = next_boards.shape[0]
    bucket_idx = torch.zeros(board_count, HC, dtype=torch.long,
                             device=settings.device)
    valid_mask = torch.zeros(board_count, HC, dtype=settings.dtype,
                             device=settings.device)
    for b_idx in range(board_count):
        next_board = card_tools.canonicalize_board(next_boards[b_idx])
        buckets = bucketer.compute_buckets(next_board)
        valid = buckets >= 0
        bucket_idx[b_idx, valid] = buckets[valid].to(torch.long).to(settings.device)
        valid_mask[b_idx, valid] = 1.0

    entry = {
        'next_boards': next_boards,
        'board_count': board_count,
        '_bucket_idx': bucket_idx,
        '_valid_mask': valid_mask,
        '_weight': 1.0 / max(compatible_board_count(board.numel()), 1),
    }
    _cache_put(board_key, entry)
    _persist_disk_cache(board_key, entry)
    return entry


class NextRoundValue:
    def __init__(self, nn, current_board: torch.Tensor):
        self.nn = nn
        self.current_board = card_tools.canonicalize_board(current_board)
        self._accum_iter = None
        self._init_bucketing()

    def _init_bucketing(self):
        entry = get_boundary_bucketing(self.current_board)
        self.next_boards = entry['next_boards']
        self.board_count = entry['board_count']
        self._bucket_idx = entry['_bucket_idx']
        self._valid_mask = entry['_valid_mask']
        self._weight = entry['_weight']

        self._ext_view = torch.zeros(
            PLAYERS, self.board_count, BC,
            dtype=settings.dtype, device=settings.device)
        self._nn_input = torch.zeros(
            self.board_count, 2 * BC + 1,
            dtype=settings.dtype, device=settings.device)
        self._nn_output = torch.zeros(
            self.board_count, 2 * BC,
            dtype=settings.dtype, device=settings.device)

    def start_computation(self, skip_iters: int):
        """Initialize per-iteration accumulation for the CFR loop.

        After this call, each invocation of ``get_value_batch`` increments an
        internal iteration counter.  Once the counter exceeds *skip_iters*,
        per-board bucket-level NN outputs and their range normalizations are
        accumulated.  Call ``get_accumulated_value_on_board`` after the CFR
        loop to retrieve the properly averaged per-board values (mirroring
        the Lua ``NextRoundValue`` accumulation pattern).
        """
        self._accum_iter = 0
        self._accum_skip_iters = skip_iters
        self._cfv_memory = None
        self._range_norm_memory = None
        self._values_prepared = False

    def get_value_batch(self, ranges_batch: torch.Tensor,
                        pot_sizes: torch.Tensor) -> torch.Tensor:
        N = ranges_batch.shape[0]
        B = self.board_count

        accumulate = False
        if self._accum_iter is not None:
            self._accum_iter += 1
            if self._accum_iter > self._accum_skip_iters:
                accumulate = True
                if self._cfv_memory is None:
                    self._cfv_memory = torch.zeros(
                        PLAYERS, N, B, BC,
                        dtype=settings.dtype, device=settings.device)
                    self._range_norm_memory = torch.zeros(
                        PLAYERS, N, B,
                        dtype=settings.dtype, device=settings.device)

        # Transients here are O(nodes x boards x buckets); the preflop
        # boundary (22100 flops) blows tens of GB in one shot. Chunk over
        # nodes so the peak stays bounded — postflop boundaries (49 boards)
        # always fit the budget in a single chunk (no hot-path overhead).
        rows_budget = max(B, int(settings.next_round_value_max_batch_rows))
        nodes_per_chunk = max(1, rows_budget // B)

        card_values = torch.zeros(
            N, PLAYERS, HC,
            dtype=settings.dtype, device=settings.device)
        for start in range(0, N, nodes_per_chunk):
            end = min(N, start + nodes_per_chunk)
            card_values[start:end] = self._value_batch_chunk(
                ranges_batch[start:end], pot_sizes[start:end],
                accumulate, start)
        return card_values

    def _value_batch_chunk(self, ranges_batch: torch.Tensor,
                           pot_sizes: torch.Tensor,
                           accumulate: bool, node_offset: int) -> torch.Tensor:
        N = ranges_batch.shape[0]
        B = self.board_count
        ext_view = torch.zeros(
            PLAYERS, N * B, BC,
            dtype=settings.dtype, device=settings.device)

        idx_flat = self._bucket_idx.unsqueeze(0).expand(N, -1, -1).reshape(N * B, HC)
        for p in range(PLAYERS):
            masked = (ranges_batch[:, p].unsqueeze(1) * self._valid_mask.unsqueeze(0))
            masked_flat = masked.reshape(N * B, HC)
            ext_view[p].scatter_add_(1, idx_flat, masked_flat)

        ext_3d = ext_view.view(PLAYERS, N, B, BC)
        range_sum = ext_3d.sum(dim=3)
        value_norm = torch.zeros_like(range_sum)
        value_norm[0] = range_sum[1]
        value_norm[1] = range_sum[0]
        safe_sum = range_sum.unsqueeze(3).clamp(min=1e-9)
        normalized = ext_3d / safe_sum

        nn_input = torch.zeros(
            N * B, 2 * BC + 1,
            dtype=settings.dtype, device=settings.device)
        nn_input[:, :BC] = normalized[0].reshape(N * B, BC)
        nn_input[:, BC:2*BC] = normalized[1].reshape(N * B, BC)
        pot_norm = (pot_sizes / settings.stack).unsqueeze(1).expand(N, B).reshape(N * B)
        nn_input[:, -1] = pot_norm

        nn_output = torch.zeros(
            N * B, 2 * BC,
            dtype=settings.dtype, device=settings.device)
        self.nn.get_value(nn_input, nn_output)
        nn_values = nn_output.view(N, B, PLAYERS, BC).permute(2, 0, 1, 3)
        nn_values = nn_values * value_norm.unsqueeze(3)

        if accumulate:
            self._cfv_memory[:, node_offset:node_offset + N].add_(nn_values)
            self._range_norm_memory[:, node_offset:node_offset + N].add_(value_norm)

        card_values = torch.zeros(
            N, PLAYERS, HC,
            dtype=settings.dtype, device=settings.device)
        idx_exp = self._bucket_idx.unsqueeze(0).expand(N, -1, -1)

        for p in range(PLAYERS):
            gathered = nn_values[p].gather(2, idx_exp)
            gathered = gathered * self._valid_mask.unsqueeze(0)
            card_values[:, p] = gathered.sum(dim=1) * self._weight

        return card_values

    def get_value_on_board(self, board: torch.Tensor, ranges: torch.Tensor,
                           pot_size: float) -> torch.Tensor:
        """Get NN-estimated CFVs for a specific next-round board.

        Unlike get_value which sums over all possible next boards, this
        returns values for one specific board.  Used by get_chance_action_cfv
        when the tree is depth-limited and chance children don't exist.

        Returns (PLAYERS, HC) CFVs (NOT multiplied by pot -- caller does that).
        """
        board_canon = card_tools.canonicalize_board(board)
        board_key = card_tools.board_to_key(board_canon)

        board_idx = -1
        for i in range(self.board_count):
            bk = card_tools.board_to_key(
                card_tools.canonicalize_board(self.next_boards[i]))
            if bk == board_key:
                board_idx = i
                break

        assert board_idx >= 0, f"Board {board.tolist()} not found in next round boards"

        bucket_idx = self._bucket_idx[board_idx]
        valid_mask = self._valid_mask[board_idx]

        ext_view = torch.zeros(PLAYERS, BC,
                               dtype=settings.dtype, device=settings.device)
        for p in range(PLAYERS):
            masked = ranges[p] * valid_mask
            ext_view[p].scatter_add_(0, bucket_idx, masked)

        range_sum = ext_view.sum(dim=1)
        value_norm = torch.zeros(PLAYERS, dtype=settings.dtype,
                                 device=settings.device)
        value_norm[0] = range_sum[1]
        value_norm[1] = range_sum[0]
        safe_sum = range_sum.unsqueeze(1).clamp(min=1e-9)
        normalized = ext_view / safe_sum

        nn_input = torch.zeros(1, 2 * BC + 1,
                               dtype=settings.dtype, device=settings.device)
        nn_input[0, :BC] = normalized[0]
        nn_input[0, BC:2 * BC] = normalized[1]
        nn_input[0, -1] = pot_size / settings.stack

        nn_output = torch.zeros(1, 2 * BC,
                                dtype=settings.dtype, device=settings.device)
        self.nn.get_value(nn_input, nn_output)

        nn_values = nn_output.view(PLAYERS, BC)
        nn_values = nn_values * value_norm.unsqueeze(1)

        card_values = torch.zeros(PLAYERS, HC,
                                  dtype=settings.dtype, device=settings.device)
        for p in range(PLAYERS):
            card_values[p] = nn_values[p][bucket_idx] * valid_mask

        return card_values

    def _prepare_accumulated_values(self):
        """Normalize accumulated bucket values by accumulated range sums."""
        if self._values_prepared:
            return
        safe_norm = self._range_norm_memory.unsqueeze(3).clamp(min=1e-9)
        self._cfv_memory.div_(safe_norm)
        self._values_prepared = True

    def get_accumulated_value_on_board(self, batch_index: int,
                                       board: torch.Tensor) -> torch.Tensor:
        """Return averaged per-board card-level CFVs from accumulated memory.

        Must only be called after the CFR loop that used ``get_value_batch``
        with accumulation enabled (via ``start_computation``).

        Returns:
            (PLAYERS, HC) CFVs — NOT multiplied by pot (caller does that).
        """
        assert self._cfv_memory is not None, \
            "No accumulated values — was start_computation / get_value_batch called?"
        self._prepare_accumulated_values()

        board_canon = card_tools.canonicalize_board(board)
        board_key = card_tools.board_to_key(board_canon)

        board_idx = -1
        for i in range(self.board_count):
            bk = card_tools.board_to_key(
                card_tools.canonicalize_board(self.next_boards[i]))
            if bk == board_key:
                board_idx = i
                break

        assert board_idx >= 0, f"Board {board.tolist()} not found in next round boards"

        bucket_idx = self._bucket_idx[board_idx]
        valid_mask = self._valid_mask[board_idx]
        bucket_values = self._cfv_memory[:, batch_index, board_idx, :]

        card_values = torch.zeros(PLAYERS, HC,
                                  dtype=settings.dtype, device=settings.device)
        for p in range(PLAYERS):
            card_values[p] = bucket_values[p][bucket_idx] * valid_mask

        return card_values

    def get_accumulated_board_table(self, batch_index: int,
                                    player: int) -> torch.Tensor:
        """(board_count, BC) averaged bucket-level CFVs for one player across
        ALL next boards — the full table behind get_accumulated_value_on_board.
        Used to persist a solved first node (bot service startup cache)."""
        assert self._cfv_memory is not None, \
            "No accumulated values — was start_computation / get_value_batch called?"
        self._prepare_accumulated_values()
        return self._cfv_memory[player, batch_index].clone()

    def get_value(self, ranges: torch.Tensor, board: torch.Tensor, pot_size: float) -> torch.Tensor:
        ext_view = self._ext_view
        ext_view.zero_()
        for p in range(PLAYERS):
            masked = ranges[p] * self._valid_mask
            ext_view[p].scatter_add_(1, self._bucket_idx, masked)

        range_sum = ext_view.sum(dim=2)
        value_norm = torch.zeros_like(range_sum)
        value_norm[0] = range_sum[1]
        value_norm[1] = range_sum[0]
        safe_sum = range_sum.unsqueeze(2).clamp(min=1e-9)
        normalized = ext_view / safe_sum

        nn_input = self._nn_input
        nn_input[:, :BC] = normalized[0]
        nn_input[:, BC:2*BC] = normalized[1]
        nn_input[:, -1] = pot_size / settings.stack

        nn_output = self._nn_output
        self.nn.get_value(nn_input, nn_output)

        nn_values = nn_output.view(self.board_count, PLAYERS, BC).permute(1, 0, 2)
        nn_values = nn_values * value_norm.unsqueeze(2)

        card_values = torch.zeros(PLAYERS, HC, dtype=settings.dtype, device=settings.device)
        for p in range(PLAYERS):
            gathered = nn_values[p].gather(1, self._bucket_idx)
            gathered = gathered * self._valid_mask
            card_values[p] = gathered.sum(dim=0) * self._weight

        return card_values

