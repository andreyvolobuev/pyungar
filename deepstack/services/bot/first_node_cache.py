"""Disk cache for the solved preflop first node.

The first-node solve costs minutes of CFR at startup but is a pure function of
(model weights, preflop CFR iterations, game constants, bucket centroids).
Everything play-time reads from it is extracted into plain tensors and stored
under data/cache/first_node/; a cache hit reconstructs a CachedFirstNode that
is numerically identical to the live Resolving and duck-types its getters.
"""

import hashlib
import json
import os

import torch

from deepstack.cards import card_tools
from deepstack import settings
from deepstack.settings import Actions
from deepstack.nets.next_round_value import get_boundary_bucketing

_FORMAT_VERSION = 1


def first_node_cache_key(models_fingerprint: str) -> str:
    """Everything the solved first node depends on, hashed."""
    from deepstack.nets.next_round_value import _centroids_fingerprint
    payload = {
        'version': _FORMAT_VERSION,
        'models': models_fingerprint,
        'cfr_iters': settings.cfr_iters[settings.PREFLOP],
        'cfr_skip_iters': settings.cfr_skip_iters[settings.PREFLOP],
        'stack': settings.stack,
        'small_blind': settings.small_blind,
        'big_blind': settings.big_blind,
        'bucket_count': settings.bucket_count,
        # Assignments mean nothing across schemes: the cached bucket-space
        # chance tables are expanded through get_boundary_bucketing at LOAD
        # time, so a solve made under one scheme must never be read back
        # under another.
        'bucket_scheme': settings.bucket_scheme,
        'aux_bucket_count': settings.aux_bucket_count,
        'bet_sizing_first': list(settings.bet_sizing_first_action.get(settings.PREFLOP, [])),
        'bet_sizing_second': list(settings.bet_sizing_second_action.get(settings.PREFLOP, [])),
        'flop_centroids': _centroids_fingerprint(settings.FLOP),
    }
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _cache_path(key: str) -> str:
    return os.path.join(settings.cache_directory, 'first_node',
                        f'first_node_{key}.pt')


def save_first_node(key: str, resolving, starting_cfvs_p1: torch.Tensor) -> bool:
    """Extract and persist a solved first node. Returns False when the solve
    is not exportable (e.g. no NN boundary) — the caller keeps the live one."""
    actions = list(resolving.get_possible_actions())
    chance = []
    for i, action in enumerate(actions):
        if action == Actions.fold:
            chance.append(None)
            continue
        data = resolving.lookahead.export_chance_cfv(i)
        if data is None:
            return False
        chance.append({k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                       for k, v in data.items()})

    results = resolving.resolve_results
    payload = {
        'version': _FORMAT_VERSION,
        'actions': [int(a) for a in actions],
        'starting_cfvs_p1': starting_cfvs_p1.cpu(),
        'strategy': results['strategy'].cpu(),
        'children_cfvs': results['children_cfvs'].cpu(),
        'opponent_range': results['opponent_range'].cpu(),
        'chance': chance,
    }
    path = _cache_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f'{path}.tmp.{os.getpid()}'
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

    # Prune entries for other keys (old model versions / CFR configs) —
    # each is ~250MB and can never be valid again.
    directory = os.path.dirname(path)
    for fname in os.listdir(directory):
        if fname.startswith('first_node_') and fname.endswith('.pt') \
                and fname != os.path.basename(path):
            try:
                os.remove(os.path.join(directory, fname))
            except OSError:
                pass
    return True


def load_first_node(key: str):
    """Returns (CachedFirstNode, starting_cfvs_p1) or None on miss/stale."""
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        d = torch.load(path, weights_only=True)
    except Exception:
        return None
    if d.get('version') != _FORMAT_VERSION:
        return None
    node = CachedFirstNode(d)
    return node, d['starting_cfvs_p1'].to(settings.device)


class CachedFirstNode:
    """Duck-types the Resolving getters ContinualResolving uses at the first
    node. Chance CFVs are expanded from the stored bucket tables through the
    (disk-cached) boundary bucketing — bit-identical to the live path."""

    def __init__(self, payload: dict):
        self._actions = [int(a) for a in payload['actions']]
        device, dtype = settings.device, settings.dtype
        self._strategy = payload['strategy'].to(device=device, dtype=dtype)
        self._children_cfvs = payload['children_cfvs'].to(device=device, dtype=dtype)
        self._opponent_range = payload['opponent_range'].to(device=device, dtype=dtype)
        self._starting_cfvs = payload['starting_cfvs_p1'].to(device=device, dtype=dtype)
        self._chance = payload['chance']  # CPU tensors; expanded rows move to device
        self._boundary = None
        self._board_index = None

    # -- Resolving-compatible getters ---------------------------------------

    def get_possible_actions(self) -> list:
        return self._actions

    def get_root_cfv(self) -> torch.Tensor:
        return self._starting_cfvs

    def get_action_strategy(self, action: int) -> torch.Tensor:
        return self._strategy[self._action_id(action)]

    def get_action_cfv(self, action: int) -> torch.Tensor:
        return self._children_cfvs[self._action_id(action)]

    def get_opponent_range(self) -> torch.Tensor:
        return self._opponent_range

    def get_chance_action_cfv(self, action: int, board: torch.Tensor) -> torch.Tensor:
        entry = self._chance[self._action_id(action)]
        assert entry is not None, f'No chance CFVs cached for action {action}'
        if entry['kind'] == 'static':
            return entry['values'].to(device=settings.device,
                                      dtype=settings.dtype).clone()

        board_idx = self._board_idx(board)
        bucket_idx = self._bucket_idx_cpu[board_idx]
        valid_mask = self._valid_mask_cpu[board_idx]
        values = entry['cfvs'][board_idx][bucket_idx] * valid_mask * entry['pot']
        return values.to(device=settings.device, dtype=settings.dtype)

    # -- internals ----------------------------------------------------------

    def _action_id(self, action: int) -> int:
        for i, a in enumerate(self._actions):
            if a == action:
                return i
        raise ValueError(f'Action {action} not found in {self._actions}')

    def _get_boundary(self) -> dict:
        if self._boundary is None:
            board = torch.tensor([], dtype=torch.long)
            self._boundary = get_boundary_bucketing(board)
            self._bucket_idx_cpu = self._boundary['_bucket_idx'].cpu()
            self._valid_mask_cpu = (self._boundary['_valid_mask']
                                    .to(torch.float32).cpu())
            self._board_index = {}
            next_boards = self._boundary['next_boards']
            for i in range(self._boundary['board_count']):
                key = card_tools.board_to_key(
                    card_tools.canonicalize_board(next_boards[i]))
                self._board_index[key] = i
        return self._boundary

    def _board_idx(self, board: torch.Tensor) -> int:
        self._get_boundary()
        key = card_tools.board_to_key(card_tools.canonicalize_board(board))
        idx = self._board_index.get(key)
        assert idx is not None, f'Board {board.tolist()} not a valid flop'
        return idx
