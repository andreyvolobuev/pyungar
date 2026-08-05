import math
import os
import threading
from collections import OrderedDict
from itertools import combinations
from typing import Optional

import numpy as np
import torch
from treys import Card, Evaluator as TreysEvaluator

from deepstack import settings
from deepstack.cards import card_tools

# ---------------------------------------------------------------------------
# Card conversion: our 0..51 encoding ↔ treys integer encoding
# ---------------------------------------------------------------------------
_TREYS_RANK_CHARS = '23456789TJQKA'
_TREYS_SUIT_CHARS = 'shdc'

_our_to_treys = np.zeros(settings.card_count, dtype=np.int64)
for _c in range(settings.card_count):
    _r = _c // 4
    _s = _c % 4
    _our_to_treys[_c] = Card.new(_TREYS_RANK_CHARS[_r] + _TREYS_SUIT_CHARS[_s])


def our_card_to_treys(card: int) -> int:
    return int(_our_to_treys[card])


def our_cards_to_treys(cards) -> list[int]:
    if isinstance(cards, torch.Tensor):
        cards = cards.tolist()
    return [int(_our_to_treys[c]) for c in cards]


_evaluator = TreysEvaluator()
_hand_cards = card_tools.get_hand_cards_tensor()  # (1326, 2) long
_HAND_C1 = _hand_cards[:, 0]
_HAND_C2 = _hand_cards[:, 1]
_HAND_NON_COLLISION = ((
    (_HAND_C1.unsqueeze(1) != _HAND_C1.unsqueeze(0))
    & (_HAND_C1.unsqueeze(1) != _HAND_C2.unsqueeze(0))
    & (_HAND_C2.unsqueeze(1) != _HAND_C1.unsqueeze(0))
    & (_HAND_C2.unsqueeze(1) != _HAND_C2.unsqueeze(0))
).to(settings.dtype).to(settings.device))

_STRENGTH_CACHE: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
_STRENGTH_CACHE_MAX = 128
_PREFLOP_STRENGTH_SAMPLE_CAP = 2000
_FLOP_STRENGTH_SAMPLE_CAP = 1176


_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache


def _cache_get(board_key):
    with _CACHE_LOCK:
        item = _STRENGTH_CACHE.get(board_key)
        if item is not None:
            _STRENGTH_CACHE.move_to_end(board_key)
        return item



def _cache_put(board_key, value):
    with _CACHE_LOCK:
        _STRENGTH_CACHE[board_key] = value
        _STRENGTH_CACHE.move_to_end(board_key)
        while len(_STRENGTH_CACHE) > _STRENGTH_CACHE_MAX:
            _STRENGTH_CACHE.popitem(last=False)



def evaluate(board_cards: list[int], hand_cards: list[int]) -> int:
    treys_board = our_cards_to_treys(board_cards)
    treys_hand = our_cards_to_treys(hand_cards)
    return _evaluator.evaluate(treys_board, treys_hand)


# ---------------------------------------------------------------------------
# Precomputed river rank table (built by scripts/build_rank_table.py).
# Ranks are suit-covariant: rank(h | B) == rank(sigma h | sigma B), so one
# row per canonical 5-card board answers any river board via a hand
# permutation — ~1ms instead of 1326 pure-Python treys evaluations (~15ms).
# ---------------------------------------------------------------------------
_RANK_TABLE = None  # {'map': {key: row}, 'ranks': int16 (M, 1326)} | False


def rank_table_path() -> str:
    return os.path.join(settings.bucket_directory, 'river_rank_table.pt')


def reset_rank_table_cache() -> None:
    global _RANK_TABLE
    _RANK_TABLE = None


_RANK_TABLE_LOCK = threading.Lock()


def _load_rank_table():
    global _RANK_TABLE
    with _RANK_TABLE_LOCK:
        if _RANK_TABLE is not None:
            return _RANK_TABLE if _RANK_TABLE is not False else None
        path = rank_table_path()
        if not os.path.exists(path):
            _RANK_TABLE = False
            return None
        d = torch.load(path, weights_only=True)
        keys = d['keys'].to(torch.long)
        _RANK_TABLE = {
            'map': {tuple(int(c) for c in k) : i for i, k in enumerate(keys.tolist())},
            'ranks': d['ranks'],
        }
        return _RANK_TABLE


def batch_eval_int16(board: torch.Tensor) -> Optional[torch.Tensor]:
    """(1326,) int16 treys ranks from the precomputed table (CPU tensor),
    or None when the table (or this board's row) is unavailable."""
    table = _load_rank_table()
    if table is None:
        return None
    key, perm_idx = card_tools.suit_canonical_perm(board)
    row_idx = table['map'].get(key)
    if row_idx is None:
        return None
    hand_perm = card_tools.hand_suit_perm_table()[perm_idx]
    return table['ranks'][row_idx][hand_perm]


def _batch_eval_treys(board: torch.Tensor) -> torch.Tensor:
    """Reference implementation: 1326 pure-Python treys evaluations."""
    board = card_tools.canonicalize_board(board)
    board_list = board.tolist()
    board_set = set(board_list)
    treys_board = our_cards_to_treys(board_list)

    ranks = np.zeros(card_tools.HAND_COUNT, dtype=np.float32)
    hands_np = _hand_cards.numpy()
    for i in range(card_tools.HAND_COUNT):
        c1 = int(hands_np[i, 0])
        c2 = int(hands_np[i, 1])
        if c1 in board_set or c2 in board_set:
            continue
        treys_hand = [int(_our_to_treys[c1]), int(_our_to_treys[c2])]
        ranks[i] = _evaluator.evaluate(treys_board, treys_hand)

    return torch.from_numpy(ranks).to(settings.device)


def batch_eval(board: torch.Tensor) -> torch.Tensor:
    board = card_tools.canonicalize_board(board)
    if board.numel() == 5:
        row = batch_eval_int16(board)
        if row is not None:
            return row.to(settings.dtype).to(settings.device)
    return _batch_eval_treys(board)



def batch_eval_fast(board: torch.Tensor) -> torch.Tensor:
    return batch_eval(board)



def _river_strength_from_ranks(board: torch.Tensor, ranks: torch.Tensor) -> torch.Tensor:
    valid = card_tools.get_possible_hand_indexes(board).to(settings.device)
    r1 = ranks.unsqueeze(1)
    r2 = ranks.unsqueeze(0)
    valid_pair = (valid.unsqueeze(1) * valid.unsqueeze(0) * _HAND_NON_COLLISION) > 0

    wins = ((r1 < r2) & valid_pair).sum(dim=1).to(settings.dtype)
    ties = ((r1 == r2) & valid_pair).sum(dim=1).to(settings.dtype)
    total = valid_pair.sum(dim=1).to(settings.dtype)

    strength = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype, device=settings.device)
    nz = total > 0
    strength[nz] = (wins[nz] + 0.5 * ties[nz]) / total[nz]
    return strength


# hand indices containing each card: (52, 51) — static, built once
_HANDS_BY_CARD_NP = None


def _hands_by_card():
    global _HANDS_BY_CARD_NP
    if _HANDS_BY_CARD_NP is None:
        hands = _hand_cards.numpy()
        _HANDS_BY_CARD_NP = [
            np.where((hands[:, 0] == c) | (hands[:, 1] == c))[0]
            for c in range(settings.card_count)
        ]
    return _HANDS_BY_CARD_NP


def _river_strength_sorted(board: torch.Tensor, ranks: torch.Tensor) -> torch.Tensor:
    """Sort-based river strength — bit-identical to the matrix reference.

    wins/ties per hand come from rank order statistics on the ~1081 valid
    hands, corrected for colliding opponents by per-card searchsorted (each
    hand collides with the two 51-hand card lists it belongs to; the hand
    itself is their only intersection, which the +1 terms restore). All
    counts are exact integers < 2^11, so (wins + 0.5*ties) / total computed
    in float32 reproduces the reference to the last bit — enforced by
    tests/test_fast_strength.py. ~20x faster than the 1326^2 matrices;
    this is the hot primitive of flop/turn bucket-feature construction.
    """
    HC = card_tools.HAND_COUNT
    r = ranks.detach().cpu().numpy().astype(np.int64)
    valid = r > 0                       # treys ranks are >= 1; 0 = blocked
    vr = r[valid]
    nv = int(valid.sum())
    if nv == 0:
        return torch.zeros(HC, dtype=settings.dtype, device=settings.device)

    sorted_vr = np.sort(vr)
    # per-hand global counts over valid hands (lower treys rank = stronger)
    right = np.searchsorted(sorted_vr, r, side='right')
    left = np.searchsorted(sorted_vr, r, side='left')
    total_worse = nv - right            # opponents I beat (incl. colliding)
    total_equal = right - left          # ties (incl. self)

    worse_coll = np.zeros(HC, dtype=np.int64)
    equal_coll = np.zeros(HC, dtype=np.int64)
    coll_cnt = np.zeros(HC, dtype=np.int64)
    for c, members_all in enumerate(_hands_by_card()):
        members = members_all[valid[members_all]]
        if members.size == 0:
            continue
        mr = r[members]
        s = np.sort(mr)
        mright = np.searchsorted(s, mr, side='right')
        mleft = np.searchsorted(s, mr, side='left')
        worse_coll[members] += s.size - mright
        equal_coll[members] += mright - mleft
        coll_cnt[members] += s.size

    # A hand belongs to exactly its two card lists, and it is their only
    # common element: non-colliding counts by inclusion-exclusion.
    wins = total_worse - worse_coll                  # self is never "worse"
    ties = total_equal - equal_coll + 1              # self counted 1-2 = -1
    opponents = nv - coll_cnt + 1                    # self counted 1-2 = -1

    strength = np.zeros(HC, dtype=np.float32)
    nz = valid & (opponents > 0)
    strength[nz] = (wins[nz].astype(np.float32)
                    + np.float32(0.5) * ties[nz].astype(np.float32)) \
        / opponents[nz].astype(np.float32)
    return torch.from_numpy(strength).to(settings.device)



def _sample_flop_completions(board: torch.Tensor, sample_cap: int) -> list[torch.Tensor]:
    board = card_tools.canonicalize_board(board)
    used = set(board.tolist())
    available = [c for c in range(settings.card_count) if c not in used]
    all_pairs = list(combinations(available, 2))
    if len(all_pairs) <= sample_cap:
        chosen = all_pairs
    else:
        # Deterministic per-board subsample so the dataset is reproducible.
        seed = abs(hash(tuple(int(x) for x in board.tolist()))) % (2**31)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(all_pairs), size=sample_cap, replace=False)
        chosen = [all_pairs[i] for i in sorted(idx.tolist())]

    out = []
    for c1, c2 in chosen:
        out.append(card_tools.canonicalize_board(torch.tensor([*board.tolist(), c1, c2], dtype=torch.long)))
    return out


def _sample_preflop_completions(sample_cap: int) -> list[torch.Tensor]:
    """Sample random 5-card complete boards for preflop equity estimation."""
    rng = np.random.RandomState(42)
    all_cards = np.arange(settings.card_count)
    boards: set[tuple[int, ...]] = set()
    while len(boards) < sample_cap:
        board = tuple(sorted(rng.choice(all_cards, size=5, replace=False).tolist()))
        boards.add(board)
    return [torch.tensor(b, dtype=torch.long) for b in sorted(boards)]


def batch_hand_strength(board: torch.Tensor) -> torch.Tensor:
    """Showdown equity of each hand from the current public state.

    River is exact. Turn is exact by averaging over all river cards. Flop and
    preflop use deterministic Monte Carlo rollouts over board completions.
    """
    board = card_tools.canonicalize_board(board)
    board_key = card_tools.board_to_key(board)
    cached = _cache_get(board_key)
    if cached is not None:
        return cached.clone()

    street = card_tools.board_to_street(board)

    if street == settings.RIVER:
        # Sort-based counting; bit-identical to _river_strength_from_ranks
        # (tests/test_fast_strength.py) and ~20x faster — this is the hot
        # primitive behind flop/turn bucket features (1176 rivers per flop).
        strengths = _river_strength_sorted(board, batch_eval(board))
        _cache_put(board_key, strengths)
        return strengths.clone()

    if street == settings.PREFLOP:
        next_boards = _sample_preflop_completions(_PREFLOP_STRENGTH_SAMPLE_CAP)
    elif street == settings.TURN:
        next_boards = card_tools.get_next_round_boards(board)
    elif street == settings.FLOP:
        next_boards = _sample_flop_completions(board, _FLOP_STRENGTH_SAMPLE_CAP)
    else:
        raise ValueError(f'batch_hand_strength: unexpected street {street}')

    accum = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype, device=settings.device)
    count = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype, device=settings.device)

    for full_board in next_boards:
        full_board = card_tools.canonicalize_board(full_board)
        river_strength = batch_hand_strength(full_board)
        valid = card_tools.get_possible_hand_indexes(full_board).to(settings.device)
        accum.add_(river_strength * valid)
        count.add_(valid)

    strengths = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype, device=settings.device)
    nz = count > 0
    strengths[nz] = accum[nz] / count[nz]

    _cache_put(board_key, strengths)
    return strengths.clone()



def hand_strength(board: torch.Tensor, hand_idx: int) -> float:
    return float(batch_hand_strength(board)[hand_idx].item())
