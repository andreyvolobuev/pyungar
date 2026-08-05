import os
import itertools
import threading

import torch
import numpy as np
from typing import Optional
from collections import OrderedDict

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator

# Sentinel rank for board-blocked hands in the vectorized rollup: larger than
# any real treys rank (7462). A blocked hand then "loses" every comparison it
# appears in, and the spurious contributions cancel exactly: for a pair
# (h1, h2), completions that block h2 (but not h1) add +1 to the entry while
# completions that block h1 (but not h2) add -1, and both counts equal the
# number of completions hitting one hand's two cards while avoiding the
# other's — symmetric, so the net error is zero. Completions blocking both
# hands compare sentinel-to-sentinel (a tie) and contribute nothing.
_BLOCKED_RANK = 30000


def preflop_equity_path() -> str:
    return os.path.join(settings.bucket_directory, 'preflop_equity.pt')

_hands = card_tools.get_hand_cards_tensor().numpy()
_h_c1 = _hands[:, 0].reshape(-1, 1)
_h_c2 = _hands[:, 1].reshape(-1, 1)
_o_c1 = _hands[:, 0].reshape(1, -1)
_o_c2 = _hands[:, 1].reshape(1, -1)
_collision = ((_h_c1 == _o_c1) | (_h_c1 == _o_c2) |
              (_h_c2 == _o_c1) | (_h_c2 == _o_c2))
HAND_COLLISION_MATRIX = torch.from_numpy(_collision.astype(np.float32))
HAND_NON_COLLISION_MATRIX = 1.0 - HAND_COLLISION_MATRIX

_TERMINAL_EQUITY_CACHE: OrderedDict[tuple[int, ...], dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache

# Disk persistence for the flop all-in rollup (C(49,2)=1176 river evals,
# ~13s of CPU per board). Stored as the raw int16 comparison sums + divisor
# (|sum| <= completions <= 1176, exact in int16), so the reloaded matrix is
# bit-identical to the computed one. Rules-only artifact: no fingerprint
# needed beyond the format version. Turn boards (draw=1, ~0.5s) are not
# persisted — recompute is cheaper than the disk churn of 8k+ files.
_ROLLUP_CACHE_VERSION = 1


def _rollup_cache_path(board_key) -> str:
    name = '-'.join(str(c) for c in board_key)
    return os.path.join(settings.cache_directory, 'terminal_equity',
                        f'{name}.pt')


def _load_rollup_sums(board_key):
    path = _rollup_cache_path(board_key)
    if not os.path.exists(path):
        return None
    try:
        d = torch.load(path, weights_only=True)
    except Exception:
        return None
    if d.get('version') != _ROLLUP_CACHE_VERSION:
        return None
    return d['sums'].to(torch.int32), int(d['divisor'])


def _persist_rollup_sums(board_key, sums: torch.Tensor, divisor: int):
    path = _rollup_cache_path(board_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f'{path}.tmp.{os.getpid()}'
    torch.save({'version': _ROLLUP_CACHE_VERSION,
                'sums': sums.to(torch.int16).cpu(),
                'divisor': int(divisor)}, tmp_path)
    os.replace(tmp_path, path)  # atomic: parallel workers may race here


def _cache_get(board_key):
    with _CACHE_LOCK:
        item = _TERMINAL_EQUITY_CACHE.get(board_key)
        if item is not None:
            _TERMINAL_EQUITY_CACHE.move_to_end(board_key)
        return item


def _cache_put(board_key, item):
    with _CACHE_LOCK:
        _TERMINAL_EQUITY_CACHE[board_key] = item
        _TERMINAL_EQUITY_CACHE.move_to_end(board_key)
        max_size = max(1, settings.terminal_equity_cache_max_size)
        while len(_TERMINAL_EQUITY_CACHE) > max_size:
            _TERMINAL_EQUITY_CACHE.popitem(last=False)


class TerminalEquity:
    def __init__(self):
        self.equity_matrix: Optional[torch.Tensor] = None
        self.fold_matrix: Optional[torch.Tensor] = None
        self._board: Optional[torch.Tensor] = None

    def set_board(self, board: torch.Tensor):
        board = card_tools.canonicalize_board(board)
        self._board = board
        board_key = card_tools.board_to_key(board)
        cached = _cache_get(board_key)
        if cached is not None:
            self.equity_matrix = cached['equity_matrix']
            self.fold_matrix = cached['fold_matrix']
            return

        self._set_call_matrix(board)
        self._set_fold_matrix(board)
        _cache_put(board_key, {
            'equity_matrix': self.equity_matrix,
            'fold_matrix': self.fold_matrix,
        })

    def _set_call_matrix(self, board: torch.Tensor):
        street = card_tools.board_to_street(board)
        HC = card_tools.HAND_COUNT

        if street == settings.RIVER:
            self.equity_matrix = torch.zeros(HC, HC, dtype=settings.dtype,
                                             device=settings.device)
            self._get_last_round_call_matrix(board, self.equity_matrix)

        elif street == settings.TURN:
            fast = self._fast_rollup_matrix(board)
            if fast is not None:
                self.equity_matrix = fast
                return
            self.equity_matrix = torch.zeros(HC, HC, dtype=settings.dtype,
                                             device=settings.device)
            next_boards = card_tools.get_next_round_boards(board)
            num_boards = next_boards.shape[0]
            tmp = torch.zeros(HC, HC, dtype=settings.dtype,
                              device=settings.device)
            for i in range(num_boards):
                river_board = next_boards[i]
                tmp.zero_()
                self._get_last_round_call_matrix(river_board, tmp)
                self.equity_matrix.add_(tmp)
            # Boards compatible with both players' hands: C(unseen - 4, draw).
            compatible = card_tools.compatible_board_count(board.numel())
            self.equity_matrix.div_(compatible)
        else:
            if street == settings.PREFLOP:
                cached = self._load_preflop_matrix()
                if cached is not None:
                    self.equity_matrix = cached
                    return
            else:
                fast = self._fast_rollup_matrix(board)
                if fast is not None:
                    self.equity_matrix = fast
                    return
            self.equity_matrix = torch.zeros(HC, HC, dtype=settings.dtype,
                                             device=settings.device)
            self._set_call_matrix_multi_street(board)

    def _load_preflop_matrix(self) -> Optional[torch.Tensor]:
        """All-in-before-flop showdown matrix from the persisted artifact
        (scripts/build_preflop_equity.py). Stored as int32 comparison sums
        over all C(52,5) rollouts; the exact expectation is sums / C(48,5)."""
        path = preflop_equity_path()
        if not os.path.exists(path):
            return None
        d = torch.load(path, weights_only=True)
        matrix = d['sums'].to(settings.dtype) / float(d['divisor'])
        matrix = matrix.to(settings.device)
        self._handle_blocking_cards(matrix, torch.tensor([], dtype=torch.long))
        matrix.mul_(HAND_NON_COLLISION_MATRIX.to(settings.device))
        return matrix

    def _fast_rollup_matrix(self, board: torch.Tensor) -> Optional[torch.Tensor]:
        """Vectorized all-in showdown matrix for turn/flop boards.

        Enumerates the unordered board completions once, reads each river's
        1326 treys ranks from the precomputed table, and accumulates the
        pairwise sign comparisons in chunked tensor ops with the blocked-hand
        sentinel (see _BLOCKED_RANK). Exact: integer comparison sums divided
        by C(unseen - 4, draw), identical in expectation to the per-river
        recursion. Returns None when the rank table is unavailable.
        """
        board = card_tools.canonicalize_board(board)
        draw = 5 - board.numel()
        board_key = card_tools.board_to_key(board)

        acc = divisor = None
        if draw == 2:
            cached = _load_rollup_sums(board_key)
            if cached is not None:
                acc, divisor = cached

        if acc is None:
            used = set(board.tolist())
            remaining = [c for c in range(settings.card_count)
                         if c not in used]

            rows = []
            board_list = board.tolist()
            for comp in itertools.combinations(remaining, draw):
                full = torch.tensor(sorted(board_list + list(comp)),
                                    dtype=torch.long)
                row = evaluator.batch_eval_int16(full)
                if row is None:
                    return None
                rows.append(row)

            ranks = torch.stack(rows)                                # (K, HC) cpu
            ranks = torch.where(ranks == 0,
                                torch.tensor(_BLOCKED_RANK, dtype=ranks.dtype),
                                ranks)

            hc = card_tools.HAND_COUNT
            acc = torch.zeros(hc, hc, dtype=torch.int32)
            chunk = 16
            for s in range(0, ranks.shape[0], chunk):
                rc = ranks[s:s + chunk]
                a = rc.unsqueeze(2)                                  # (k, HC, 1)
                b = rc.unsqueeze(1)                                  # (k, 1, HC)
                acc.add_((a > b).sum(dim=0).to(torch.int32))
                acc.sub_((a < b).sum(dim=0).to(torch.int32))

            # Unordered completions; each contributes once. Expectation over
            # the completions compatible with both hands: C(unseen - 4, draw).
            import math
            divisor = math.comb(
                settings.card_count - board.numel()
                - settings.player_count * settings.hand_card_count,
                draw)
            if draw == 2:
                _persist_rollup_sums(board_key, acc, divisor)

        matrix = acc.to(settings.dtype).to(settings.device)
        matrix.div_(float(divisor))
        matrix.mul_(HAND_NON_COLLISION_MATRIX.to(settings.device))
        self._handle_blocking_cards(matrix, board)
        return matrix

    def _set_call_matrix_multi_street(self, board: torch.Tensor):
        street = card_tools.board_to_street(board)
        if street == settings.RIVER:
            self._get_last_round_call_matrix(board, self.equity_matrix)
            return

        next_boards = card_tools.get_next_round_boards(board)
        num_boards = next_boards.shape[0]
        tmp_equity = TerminalEquity()

        for i in range(num_boards):
            tmp_equity.equity_matrix = torch.zeros(card_tools.HAND_COUNT, card_tools.HAND_COUNT,
                                                   dtype=settings.dtype, device=settings.device)
            tmp_equity._set_call_matrix_multi_street(next_boards[i])
            self.equity_matrix.add_(tmp_equity.equity_matrix)

        # Boards compatible with both players' hands: C(unseen - 4, draw).
        # NOT num_boards - 4: that shortcut only holds for 1-card draws —
        # for the preflop 3-card flop it gives 22096 instead of C(48,3)=17296.
        board_size = board.numel() if board is not None else 0
        compatible = card_tools.compatible_board_count(board_size)
        self.equity_matrix.div_(compatible)

    def _get_last_round_call_matrix(self, board: torch.Tensor,
                                    call_matrix: torch.Tensor):
        board = card_tools.canonicalize_board(board)
        ranks = evaluator.batch_eval(board).to(settings.device)
        r1 = ranks.unsqueeze(1)
        r2 = ranks.unsqueeze(0)
        valid_mask = (r1 > 0) & (r2 > 0)

        call_matrix.zero_()
        call_matrix.sub_((r1 < r2).float())
        call_matrix.add_((r1 > r2).float())
        call_matrix.mul_(valid_mask.float())
        call_matrix.mul_(HAND_NON_COLLISION_MATRIX.to(settings.device))
        self._handle_blocking_cards(call_matrix, board)

    def _set_fold_matrix(self, board: torch.Tensor):
        self.fold_matrix = HAND_NON_COLLISION_MATRIX.clone().to(settings.device)
        self._handle_blocking_cards(self.fold_matrix, board)

    def _handle_blocking_cards(self, matrix: torch.Tensor, board: torch.Tensor):
        mask = card_tools.get_possible_hand_indexes(board)
        matrix.mul_(mask.unsqueeze(0))
        matrix.mul_(mask.unsqueeze(1))

    def call_value(self, ranges: torch.Tensor, result: torch.Tensor):
        torch.mm(ranges, self.equity_matrix, out=result)

    def fold_value(self, ranges: torch.Tensor, result: torch.Tensor):
        torch.mm(ranges, self.fold_matrix, out=result)

    def tree_node_call_value(self, ranges: torch.Tensor, result: torch.Tensor):
        self.call_value(ranges[0].unsqueeze(0), result[1].unsqueeze(0))
        self.call_value(ranges[1].unsqueeze(0), result[0].unsqueeze(0))

    def tree_node_fold_value(self, ranges: torch.Tensor,
                             result: torch.Tensor,
                             folding_player: int):
        self.fold_value(ranges[0].unsqueeze(0), result[1].unsqueeze(0))
        self.fold_value(ranges[1].unsqueeze(0), result[0].unsqueeze(0))
        result[folding_player].mul_(-1)

    def get_call_matrix(self) -> torch.Tensor:
        return self.equity_matrix

