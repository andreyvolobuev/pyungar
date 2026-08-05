"""Generates random but structured player ranges for training data.

Ranges are not uniformly random — they have correlation with hand strength,
mimicking real poker ranges where similar-strength hands have similar
probabilities.

Algorithm: recursive binary splitting on hands sorted by *hand strength*.
The DeepStack supplement explicitly defines the split order using hand
strength against a uniformly random hand from the current public state.
"""

import threading
from collections import OrderedDict

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator

HC = card_tools.HAND_COUNT
_RANGE_ORDER_CACHE: OrderedDict[tuple[int, ...], tuple[torch.Tensor, int, torch.Tensor]] = OrderedDict()
_RANGE_ORDER_CACHE_MAX = 128


_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache


def _cache_get(board_key):
    with _CACHE_LOCK:
        item = _RANGE_ORDER_CACHE.get(board_key)
        if item is not None:
            _RANGE_ORDER_CACHE.move_to_end(board_key)
        return item


def _cache_put(board_key, item):
    with _CACHE_LOCK:
        _RANGE_ORDER_CACHE[board_key] = item
        _RANGE_ORDER_CACHE.move_to_end(board_key)
        while len(_RANGE_ORDER_CACHE) > _RANGE_ORDER_CACHE_MAX:
            _RANGE_ORDER_CACHE.popitem(last=False)


class RangeGenerator:
    """Generates random ranges for a given board."""

    def __init__(self):
        self.possible_hands_count: int = 0
        self.possible_hands_mask: torch.Tensor = None
        self.reverse_order: torch.Tensor = None

    def set_board(self, board: torch.Tensor):
        """Set the board. Must be called before generate_range.

        The paper sorts hands by hand strength vs. a uniformly random
        opponent on the current public state.
        """
        board = card_tools.canonicalize_board(board)
        board_key = card_tools.board_to_key(board)
        cached = _cache_get(board_key)
        if cached is not None:
            self.possible_hands_mask, self.possible_hands_count, self.reverse_order = cached
            return

        hand_strengths = evaluator.batch_hand_strength(board).to(settings.device)

        possible = card_tools.get_possible_hand_indexes(board)
        self.possible_hands_mask = possible > 0
        self.possible_hands_count = int(self.possible_hands_mask.sum().item())

        valid_strengths = hand_strengths[self.possible_hands_mask]
        _, order = valid_strengths.sort()
        _, self.reverse_order = order.sort()

        _cache_put(board_key, (
            self.possible_hands_mask,
            self.possible_hands_count,
            self.reverse_order,
        ))

    def generate_range(self, out: torch.Tensor):
        """Generate a batch of random ranges.

        Args:
            out: (batch, HC) tensor to fill with the generated ranges.
                 Will be zeroed first; impossible hands stay at 0.
        """
        batch_size = out.shape[0]
        sorted_range = torch.zeros(
            batch_size, self.possible_hands_count,
            dtype=settings.dtype, device=settings.device)

        mass = torch.ones(batch_size, dtype=settings.dtype, device=settings.device)
        self._generate_recursion(sorted_range, mass)

        reordered = sorted_range.gather(
            1, self.reverse_order.unsqueeze(0).expand(batch_size, -1))

        out.zero_()
        mask_expanded = self.possible_hands_mask.unsqueeze(0).expand(batch_size, -1)
        out[mask_expanded] = reordered.reshape(-1)

    def _generate_recursion(self, cards: torch.Tensor, mass: torch.Tensor):
        """Recursively split probability mass between halves of the range.

        Args:
            cards: (batch, K) section of the range tensor to fill.
            mass: (batch,) remaining probability for each batch element.
        """
        card_count = cards.shape[1]
        if card_count == 1:
            cards[:, 0] = mass
            return

        rand = torch.rand(mass.shape[0], dtype=settings.dtype, device=settings.device)
        mass1 = mass * rand
        mass2 = mass - mass1

        half = card_count // 2

        self._generate_recursion(cards[:, :half], mass1)
        self._generate_recursion(cards[:, half:], mass2)

