import threading

import torch
from typing import Optional
from collections import OrderedDict

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

HC = card_tools.HAND_COUNT

_BUCKET_CONVERSION_CACHE: OrderedDict[tuple[tuple[int, ...], int], dict] = OrderedDict()
_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache


def _cache_get(cache_key):
    with _CACHE_LOCK:
        item = _BUCKET_CONVERSION_CACHE.get(cache_key)
        if item is not None:
            _BUCKET_CONVERSION_CACHE.move_to_end(cache_key)
        return item


def _cache_put(cache_key, item):
    with _CACHE_LOCK:
        _BUCKET_CONVERSION_CACHE[cache_key] = item
        _BUCKET_CONVERSION_CACHE.move_to_end(cache_key)
        max_size = max(1, settings.bucket_conversion_cache_max_size)
        while len(_BUCKET_CONVERSION_CACHE) > max_size:
            _BUCKET_CONVERSION_CACHE.popitem(last=False)


class BucketConversion:
    """Converts between hand-level and bucket-level representations.

    Ranges are summed into buckets. Counterfactual values are averaged inside
    each bucket so that a single predicted bucket value can be broadcast back
    to every hand assigned to that bucket.
    """

    def __init__(self, bucket_count: int = None):
        self.bucket_count: int = bucket_count or bucketer.get_bucket_count()
        self._range_matrix: Optional[torch.Tensor] = None
        self._value_matrix: Optional[torch.Tensor] = None
        self._reverse_value_matrix: Optional[torch.Tensor] = None
        self._possible_bucket_mask: Optional[torch.Tensor] = None
        self._bucket_counts: Optional[torch.Tensor] = None
        self._board_key: Optional[tuple[int, ...]] = None

    def set_board(self, board: torch.Tensor):
        board = card_tools.canonicalize_board(board)
        board_key = card_tools.board_to_key(board)
        self._board_key = board_key
        # The matrices encode one bucket ASSIGNMENT, so the scheme that
        # produced it is part of their identity — without it a mid-process
        # switch silently reuses the previous scheme's matrices.
        cache_key = (board_key, int(self.bucket_count),
                     getattr(settings, 'bucket_scheme', 'global'))

        cached = _cache_get(cache_key)
        if cached is not None:
            self._range_matrix = cached['range_matrix']
            self._value_matrix = cached['value_matrix']
            self._reverse_value_matrix = cached['reverse_value_matrix']
            self._possible_bucket_mask = cached['possible_bucket_mask']
            self._bucket_counts = cached['bucket_counts']
            return

        buckets = bucketer.compute_buckets(board)
        if self.bucket_count != int(buckets[buckets >= 0].max().item()) + 1 and board.numel() == 0:
            # Preflop auxiliary network uses 169 buckets; regular post-flop uses 1000.
            # The preflop bucketer already produces 169 strategic classes.
            pass

        range_matrix = torch.zeros(
            HC, self.bucket_count, dtype=settings.dtype, device=settings.device)

        valid = buckets >= 0
        if valid.any():
            hand_idx = torch.arange(HC, device=settings.device, dtype=torch.long)[valid.to(settings.device)]
            bucket_idx = buckets.to(settings.device)[valid].to(torch.long)
            range_matrix[hand_idx, bucket_idx] = 1.0

        bucket_counts = range_matrix.sum(dim=0)
        safe_counts = bucket_counts.clamp(min=1.0)
        value_matrix = range_matrix / safe_counts.unsqueeze(0)
        reverse_value_matrix = range_matrix.t().clone()
        possible_bucket_mask = bucket_counts.clamp(max=1.0)

        self._range_matrix = range_matrix
        self._value_matrix = value_matrix
        self._reverse_value_matrix = reverse_value_matrix
        self._possible_bucket_mask = possible_bucket_mask
        self._bucket_counts = bucket_counts

        _cache_put(cache_key, {
            'range_matrix': range_matrix,
            'value_matrix': value_matrix,
            'reverse_value_matrix': reverse_value_matrix,
            'possible_bucket_mask': possible_bucket_mask,
            'bucket_counts': bucket_counts,
        })

    def card_range_to_bucket_range(self, card_range: torch.Tensor) -> torch.Tensor:
        return card_range @ self._range_matrix

    def card_value_to_bucket_value(self, card_value: torch.Tensor,
                                   card_range: torch.Tensor) -> torch.Tensor:
        """Range-weighted mean of hand values per bucket.

        bucket_v(b) = sum_{h in b} r(h) v(h) / sum_{h in b} r(h), so that
        sum_b r_b v_b == sum_h r(h) v(h) — the identity the decoder
        (broadcast) and the network's zero-sum output layer both assume.
        Buckets with no range mass fall back to the unweighted mean.
        """
        mass = card_range @ self._range_matrix
        weighted = (card_range * card_value) @ self._range_matrix
        fallback = card_value @ self._value_matrix
        return torch.where(mass > 1e-9, weighted / mass.clamp(min=1e-9),
                           fallback)

    def bucket_value_to_card_value(self, bucket_value: torch.Tensor) -> torch.Tensor:
        return bucket_value @ self._reverse_value_matrix

    def get_possible_bucket_mask(self) -> torch.Tensor:
        return self._possible_bucket_mask.clone()

