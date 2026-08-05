import math
import threading

import torch
import itertools
import numpy as np
from typing import Optional

from deepstack import settings

# ---------------------------------------------------------------------------
# Card representation
# Cards are integers 0..51.
#   rank = card // 4          (0=2, 1=3, …, 12=Ace)
#   suit = card % 4           (0=spades, 1=hearts, 2=diamonds, 3=clubs)
# ---------------------------------------------------------------------------
CARD_COUNT = settings.card_count  # 52

RANK_STRINGS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
SUIT_STRINGS = ['s', 'h', 'd', 'c']


def card_to_string(card: int) -> str:
    return RANK_STRINGS[card // 4] + SUIT_STRINGS[card % 4]


def string_to_card(s: str) -> int:
    rank = RANK_STRINGS.index(s[0])
    suit = SUIT_STRINGS.index(s[1])
    return rank * 4 + suit


def cards_to_string(cards) -> str:
    if isinstance(cards, torch.Tensor):
        cards = cards.tolist()
    return ' '.join(card_to_string(int(c)) for c in cards)


def string_to_board(s: str) -> torch.Tensor:
    """Parse a board string into a canonical card tensor.

    Accepts "KdJsQsAc", "Kd Js Qs Ac", or "Kd,Js,Qs,Ac". Returns the sorted
    (canonical) card tensor; raises ValueError on bad/duplicate cards.
    """
    s = s.strip()
    if not s:
        return torch.tensor([], dtype=torch.long)
    if ' ' in s or ',' in s:
        toks = [t for t in s.replace(',', ' ').split() if t]
    else:
        if len(s) % 2 != 0:
            raise ValueError(f'Bad board string {s!r}: odd length')
        toks = [s[i:i + 2] for i in range(0, len(s), 2)]
    cards = [string_to_card(t) for t in toks]
    if len(set(cards)) != len(cards):
        raise ValueError(f'Duplicate card in board {s!r}')
    return canonicalize_board(torch.tensor(cards, dtype=torch.long))


def canonicalize_board(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Return board cards in a canonical order.

    DeepStack reasons over the public state, where board-card order is not
    semantically meaningful.  Canonicalizing once prevents the NN pipeline,
    caches, and dataset generation from treating different permutations of the
    same board as different situations.
    """
    if board is None:
        return torch.tensor([], dtype=torch.long)
    if not isinstance(board, torch.Tensor):
        board = torch.tensor(board, dtype=torch.long)
    board = board.to(torch.long).view(-1)
    if board.numel() <= 1:
        return board.clone()
    return torch.sort(board).values


def board_to_key(board: Optional[torch.Tensor]) -> tuple[int, ...]:
    board = canonicalize_board(board)
    if board.numel() == 0:
        return ()
    return tuple(int(c) for c in board.tolist())


# All 24 permutations of the four suits, used for suit-isomorphic canonicalization.
_SUIT_PERMS = tuple(itertools.permutations(range(settings.suit_count)))


def suit_canonical_key(board: Optional[torch.Tensor]) -> tuple[int, ...]:
    """Canonical key of a board under suit isomorphism.

    Poker hand strength is invariant to relabeling suits, so two boards that
    differ only by a permutation of suits are strategically identical. This
    returns the lexicographically smallest sorted card tuple over all 4! suit
    relabelings, giving one stable key per suit-isomorphism class. (Stronger
    than ``board_to_key``, which only sorts.)
    """
    board = canonicalize_board(board)
    if board.numel() == 0:
        return ()
    cards = [int(c) for c in board.tolist()]
    best = None
    for perm in _SUIT_PERMS:
        relabeled = tuple(sorted((c // settings.suit_count) * settings.suit_count
                                 + perm[c % settings.suit_count] for c in cards))
        if best is None or relabeled < best:
            best = relabeled
    return best


def suit_canonical_board(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Representative board (card tensor) for a board's suit-isomorphism class."""
    return torch.tensor(suit_canonical_key(board), dtype=torch.long)


def suit_canonical_perm(board: Optional[torch.Tensor]) -> tuple[tuple[int, ...], int]:
    """Canonical key AND the index (into _SUIT_PERMS) of a permutation that
    maps this board onto that canonical representative.

    Any permutation reaching the canonical key is equivalent for bucket
    lookups: two such permutations differ by an automorphism of the canonical
    board, which preserves equity features and therefore bucket assignments.
    """
    board = canonicalize_board(board)
    cards = [int(c) for c in board.tolist()]
    best = None
    best_perm = 0
    for pi, perm in enumerate(_SUIT_PERMS):
        relabeled = tuple(sorted((c // settings.suit_count) * settings.suit_count
                                 + perm[c % settings.suit_count] for c in cards))
        if best is None or relabeled < best:
            best = relabeled
            best_perm = pi
    return best, best_perm


_HAND_SUIT_PERMS: Optional[torch.Tensor] = None
_HAND_SUIT_PERMS_LOCK = threading.Lock()


def hand_suit_perm_table() -> torch.Tensor:
    """(24, 1326) long tensor: row p maps hand index i to the index of the
    hand obtained by relabeling suits with _SUIT_PERMS[p]."""
    global _HAND_SUIT_PERMS
    with _HAND_SUIT_PERMS_LOCK:
        if _HAND_SUIT_PERMS is None:
            table = np.zeros((len(_SUIT_PERMS), HAND_COUNT), dtype=np.int64)
            for pi, perm in enumerate(_SUIT_PERMS):
                card_map = np.array([(c // settings.suit_count) * settings.suit_count
                                     + perm[c % settings.suit_count]
                                     for c in range(CARD_COUNT)], dtype=np.int64)
                c1 = card_map[_hand_to_cards[:, 0]]
                c2 = card_map[_hand_to_cards[:, 1]]
                table[pi] = _cards_to_hand[c1, c2]
            _HAND_SUIT_PERMS = torch.from_numpy(table)
        return _HAND_SUIT_PERMS


# ---------------------------------------------------------------------------
# Hand (hole-card pair) representation
# A hand is a pair (c1, c2) with c1 < c2.
# There are C(52,2) = 1326 possible hands, indexed 0..1325.
# ---------------------------------------------------------------------------
HAND_COUNT = CARD_COUNT * (CARD_COUNT - 1) // 2  # 1326

# Precompute lookup tables
_hand_to_cards = []  # index → (c1, c2)
_cards_to_hand = np.full((CARD_COUNT, CARD_COUNT), -1, dtype=np.int32)

_idx = 0
for c1 in range(CARD_COUNT):
    for c2 in range(c1 + 1, CARD_COUNT):
        _hand_to_cards.append((c1, c2))
        _cards_to_hand[c1, c2] = _idx
        _cards_to_hand[c2, c1] = _idx
        _idx += 1

assert _idx == HAND_COUNT
_hand_to_cards = np.array(_hand_to_cards, dtype=np.int32)  # (1326, 2)


def hand_index(c1: int, c2: int) -> int:
    """Index (0..1325) for a hole-card pair. Order doesn't matter."""
    return int(_cards_to_hand[c1, c2])


def index_to_hand(idx: int) -> tuple[int, int]:
    """(c1, c2) for a given hand index, c1 < c2."""
    return int(_hand_to_cards[idx, 0]), int(_hand_to_cards[idx, 1])


def get_hand_cards_tensor() -> torch.Tensor:
    """Returns a (1326, 2) int tensor of all hand card pairs."""
    return torch.from_numpy(_hand_to_cards).to(torch.long)


# ---------------------------------------------------------------------------
# Board / hand validity
# ---------------------------------------------------------------------------
def get_possible_hand_indexes(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Binary mask (1326,) — 1 for hands that don't collide with the board.

    Args:
        board: int tensor of board cards, or None / empty tensor for preflop.
    Returns:
        Float tensor of shape (1326,) on settings.device.
    """
    board = canonicalize_board(board)
    if board.numel() == 0:
        return torch.ones(HAND_COUNT, dtype=settings.dtype, device=settings.device)

    hands = torch.from_numpy(_hand_to_cards).to(torch.long)  # (1326, 2)
    board_cards = board.to(torch.long).view(1, -1)  # (1, B)

    c1_blocked = (hands[:, 0:1] == board_cards).any(dim=1)  # (1326,)
    c2_blocked = (hands[:, 1:2] == board_cards).any(dim=1)  # (1326,)
    blocked = c1_blocked | c2_blocked

    mask = (~blocked).to(settings.dtype).to(settings.device)
    return mask


def get_impossible_hand_indexes(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Inverse of get_possible_hand_indexes."""
    return 1.0 - get_possible_hand_indexes(board)


def get_blocked_hand_indexes(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Alias for get_impossible_hand_indexes (hands blocked by board cards)."""
    return get_impossible_hand_indexes(board)


def get_uniform_range(board: Optional[torch.Tensor]) -> torch.Tensor:
    """Uniform probability over valid hands given the board. Shape (1326,)."""
    mask = get_possible_hand_indexes(board)
    total = mask.sum()
    if total > 0:
        mask = mask / total
    return mask


def get_random_range(board: Optional[torch.Tensor],
                     generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Random range: random positive weight on each valid hand, normalized."""
    mask = get_possible_hand_indexes(board)
    rng = torch.rand(HAND_COUNT, dtype=settings.dtype,
                     device=settings.device, generator=generator)
    rng = rng * mask
    total = rng.sum()
    if total > 0:
        rng = rng / total
    return rng


def normalize_range(board: Optional[torch.Tensor],
                    range_vec: torch.Tensor,
                    out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Zero out blocked hands and normalize.

    If *out* is provided the result is written there (in-place friendly).
    """
    mask = get_possible_hand_indexes(board)
    if out is None:
        out = range_vec * mask
    else:
        torch.mul(range_vec, mask, out=out)
    total = out.sum()
    if total > 0:
        out.div_(total)
    return out


# ---------------------------------------------------------------------------
# Street detection
# ---------------------------------------------------------------------------
def board_to_street(board: Optional[torch.Tensor]) -> int:
    """Returns the street index (0=preflop … 3=river) based on board size."""
    board = canonicalize_board(board)
    if board.numel() == 0:
        return settings.PREFLOP
    n = board.numel()
    for street in range(settings.streets_count):
        if settings.board_cards_cumulative[street] == n:
            return street
    raise ValueError(f'Invalid board size: {n}')


def compatible_board_count(board_size: int) -> int:
    """Number of next-street boards compatible with BOTH players' hands.

    P(next board | h1, h2) = 1 / C(unseen - 4, draw): all four hole cards
    are excluded from the deck. Every solver component that averages over
    future boards (lookahead chance nodes, NN boundary weights, all-in
    terminal equity) must use this same constant, or identical showdowns
    reached through different action sequences get different values.
    Turn->river: 44; flop->turn: 45; preflop->flop: C(48,3)=17296.
    """
    street = settings.board_cards_cumulative.index(board_size)
    draw = settings.board_cards_per_street[street + 1]
    unseen = settings.card_count - board_size
    return math.comb(
        unseen - settings.player_count * settings.hand_card_count, draw)


# ---------------------------------------------------------------------------
# Board enumeration
# ---------------------------------------------------------------------------
def get_next_round_boards(board: Optional[torch.Tensor]) -> torch.Tensor:
    """All possible boards after dealing the next street's cards.

    Args:
        board: current board cards (or None/empty for preflop).
    Returns:
        Tensor of shape (N, board_size_after_deal) with int64 card indices.
    """
    board = canonicalize_board(board)
    street = board_to_street(board)
    assert street < settings.RIVER, 'No next round after river'

    next_street = street + 1
    new_cards_count = settings.board_cards_per_street[next_street]

    used = set(board.tolist()) if board.numel() > 0 else set()
    available = [c for c in range(CARD_COUNT) if c not in used]
    combos = list(itertools.combinations(available, new_cards_count))

    existing = board.numel()
    result_size = existing + new_cards_count
    result = torch.zeros(len(combos), result_size, dtype=torch.long)

    for i, combo in enumerate(combos):
        if existing > 0:
            result[i, :existing] = board
        result[i, existing:] = torch.tensor(combo, dtype=torch.long)
        result[i] = canonicalize_board(result[i])

    return result


def get_flop_boards_count() -> int:
    """C(52, 3) = 22100"""
    return CARD_COUNT * (CARD_COUNT - 1) * (CARD_COUNT - 2) // 6


def get_turn_boards_count(board: torch.Tensor) -> int:
    """Given a flop board (3 cards), number of possible turn cards."""
    board = canonicalize_board(board)
    return CARD_COUNT - board.numel()


def get_river_boards_count(board: torch.Tensor) -> int:
    """Given a turn board (4 cards), number of possible river cards."""
    board = canonicalize_board(board)
    return CARD_COUNT - board.numel()


# ---------------------------------------------------------------------------
# Batch operations — used heavily in lookahead and terminal equity
# ---------------------------------------------------------------------------
def get_possible_hand_indexes_batch(boards: torch.Tensor) -> torch.Tensor:
    """Compute hand masks for a batch of boards at once.

    Args:
        boards: (N, board_size) tensor of board cards.
    Returns:
        (N, 1326) float mask tensor.
    """
    if boards.numel() == 0:
        return torch.ones(boards.shape[0], HAND_COUNT,
                          dtype=settings.dtype, device=settings.device)

    boards = torch.sort(boards.to(torch.long), dim=1).values
    n = boards.shape[0]
    hands = torch.from_numpy(_hand_to_cards).to(torch.long)  # (1326, 2)
    c1 = hands[:, 0]  # (1326,)
    c2 = hands[:, 1]  # (1326,)

    mask = torch.ones(n, HAND_COUNT, dtype=settings.dtype)
    for col in range(boards.shape[1]):
        board_card = boards[:, col].unsqueeze(1)  # (N, 1)
        blocked_c1 = (c1.unsqueeze(0) == board_card).float()  # (N, 1326)
        blocked_c2 = (c2.unsqueeze(0) == board_card).float()
        mask = mask * (1.0 - blocked_c1) * (1.0 - blocked_c2)

    return mask.to(settings.device)

