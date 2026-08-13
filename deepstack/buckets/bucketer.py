"""Hand bucketing using K-means clustering with Earth Mover's Distance.

Turn/flop buckets use a SINGLE GLOBAL clustering (DeepStack Supplement, p.11:
"cluster strategically similar hands using k-means clustering with earth
mover's distance over hand-strength-like features ... 1,000 clusters").

The clustering is fit ONCE over (board, hand) equity-distribution features and
its centroids are persisted under ``settings.bucket_directory``. Every board
then assigns its hands to the NEAREST global centroid. This guarantees that
bucket index ``b`` means the same strategic cluster on every board — the
property the value network relies on, since the board is not a network input.

River uses per-board k-means (it is only an in-solve abstraction with no
neural network, so cross-board label consistency is not required). Preflop
uses 169 fixed hand types.

Features for turn/flop are built from *future showdown equity* distributions
(CDF histograms), not from immediate Treys ranks on incomplete boards; flop
features use full turn+river completions.
"""

import os
import threading
from collections import OrderedDict
from itertools import combinations

import numpy as np
import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator

BUCKET_COUNT = settings.bucket_count
_N_HIST_BINS = 50
_KMEANS_MAX_ITERS = 50
_KMEANS_SEED = 42
_FLOP_BUCKET_SAMPLE_CAP = 1176
# keyed by (board key, settings.bucket_scheme) — see compute_buckets
_BUCKET_CACHE: OrderedDict[tuple, torch.Tensor] = OrderedDict()
_BUCKET_CACHE_MAX = 256

# Streets that use the global clustering (fed to cross-board value networks).
_GLOBAL_STREETS = (settings.FLOP, settings.TURN)
_STREET_NAMES = {settings.FLOP: 'flop', settings.TURN: 'turn'}
# In-memory cache of loaded centroids: street -> np.ndarray (k, n_bins).
_GLOBAL_CENTROIDS: dict[int, np.ndarray] = {}
_CENTROIDS_LOCK = threading.Lock()


def get_bucket_count() -> int:
    return BUCKET_COUNT


def centroids_path(street: int) -> str:
    """Filesystem path for a street's persisted global centroids."""
    name = _STREET_NAMES.get(street, f'street_{street}')
    return os.path.join(settings.bucket_directory, f'{name}_centroids.npz')


def bucket_table_path(street: int, scheme: str = 'global') -> str:
    """Path of the precomputed per-canonical-board bucket table.

    One table per scheme: a table stores ASSIGNMENTS, so the global table's
    rows are meaningless under a coverage scheme and vice versa. The global
    name is left unsuffixed so existing artifacts keep working.
    """
    name = _STREET_NAMES.get(street, f'street_{street}')
    suffix = '' if scheme == 'global' else f'_{scheme}'
    return os.path.join(settings.bucket_directory,
                        f'{name}_bucket_table{suffix}.pt')


# street -> {'map': {key: row}, 'buckets': int16 (M, 1326)} | False (absent)
_BUCKET_TABLES: dict = {}


def reset_bucket_table_cache() -> None:
    _BUCKET_TABLES.clear()


_BUCKET_TABLES_LOCK = threading.Lock()


def _load_bucket_table(street: int, scheme: str = 'global'):
    with _BUCKET_TABLES_LOCK:
        cached = _BUCKET_TABLES.get((street, scheme))
        if cached is not None:
            return cached if cached is not False else None
        path = bucket_table_path(street, scheme)
        if not os.path.exists(path):
            _BUCKET_TABLES[(street, scheme)] = False
            return None
        d = torch.load(path, weights_only=True)
        table = {
            'map': {tuple(int(c) for c in k.tolist()): i
                    for i, k in enumerate(d['keys'])},
            'buckets': d['buckets'],
        }
        _BUCKET_TABLES[(street, scheme)] = table
        return table


def _table_lookup(board: torch.Tensor, street: int,
                  buckets: torch.Tensor, scheme: str = 'global'):
    """Answer compute_buckets from the persisted canonical table, if present.

    Bucket assignment is suit-covariant — bucket(h | B) equals
    bucket(sigma h | sigma B) for any suit relabeling sigma — because equity
    CDF features are invariant under joint relabeling, so the nearest
    centroid is unchanged. We map the board onto its canonical
    representative and gather the stored row through the corresponding hand
    permutation. Returns None when no table row is available (fall back to
    the direct CDF computation).
    """
    table = _load_bucket_table(street, scheme)
    if table is None:
        return None
    if scheme != 'global':
        # Suit-covariance does NOT hold for the coverage schemes: rank_buckets
        # breaks ties in hand strength by HAND INDEX, which a suit relabeling
        # changes, so sigma-mapping a stored row yields a different assignment
        # (measured: only 1 board in 8 matched). Exact key match only — the
        # corpus boards are exactly the canonical set, so every query hits.
        row_idx = table['map'].get(card_tools.board_to_key(board))
        if row_idx is None:
            return None
        buckets[:] = table['buckets'][row_idx].to(torch.long)
        return buckets
    key, perm_idx = card_tools.suit_canonical_perm(board)
    row_idx = table['map'].get(key)
    if row_idx is None:
        return None
    row = table['buckets'][row_idx].to(torch.long)           # canonical space
    hand_perm = card_tools.hand_suit_perm_table()[perm_idx]  # i -> idx(sigma h_i)
    buckets[:] = row[hand_perm]
    return buckets


def reset_centroid_cache() -> None:
    """Drop the in-memory centroid cache (forces reload from disk)."""
    _GLOBAL_CENTROIDS.clear()


def load_centroids(street: int) -> np.ndarray:
    """Load (and memoize) the global centroids for a street.

    Raises a clear error if they have not been fit yet — fitting must happen
    once up-front (``scripts/fit_buckets.py``) so all data-generation workers
    and inference share identical cluster definitions.
    """
    with _CENTROIDS_LOCK:
        cached = _GLOBAL_CENTROIDS.get(street)
        if cached is not None:
            return cached
        path = centroids_path(street)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No global bucket centroids for street {street} at {path}. "
                f"Fit them first:  python scripts/fit_buckets.py --street "
                f"{_STREET_NAMES.get(street, street)}")
        centroids = np.load(path)['centroids'].astype(np.float32)
        _GLOBAL_CENTROIDS[street] = centroids
        return centroids



_CACHE_LOCK = threading.Lock()  # concurrent solves share this cache


def _cache_get(board_key):
    with _CACHE_LOCK:
        item = _BUCKET_CACHE.get(board_key)
        if item is not None:
            _BUCKET_CACHE.move_to_end(board_key)
        return item



def _cache_put(board_key, value):
    with _CACHE_LOCK:
        _BUCKET_CACHE[board_key] = value
        _BUCKET_CACHE.move_to_end(board_key)
        # Read the bound from settings on every put so a training run can
        # raise it (DEEPSTACK_BUCKET_CACHE) without touching play defaults.
        while len(_BUCKET_CACHE) > max(1, getattr(settings, 'bucket_cache_max_size',
                                                  _BUCKET_CACHE_MAX)):
            _BUCKET_CACHE.popitem(last=False)



def current_scheme() -> str:
    """The active turn/flop bucket ASSIGNMENT scheme (settings.bucket_scheme)."""
    scheme = getattr(settings, 'bucket_scheme', 'global')
    if scheme not in settings.bucket_schemes:
        raise ValueError(
            f"Unknown settings.bucket_scheme {scheme!r}; expected one of "
            f"{', '.join(settings.bucket_schemes)}.")
    return scheme


def compute_buckets(board: torch.Tensor) -> torch.Tensor:
    board = card_tools.canonicalize_board(board)
    board_key = card_tools.board_to_key(board)
    scheme = current_scheme()
    # The scheme is part of the cache key: the cached vector IS the scheme's
    # answer, and nothing else would notice a mid-process switch.
    cached = _cache_get((board_key, scheme))
    if cached is not None:
        return cached.clone()

    HC = card_tools.HAND_COUNT
    buckets = torch.full((HC,), -1, dtype=torch.long)
    street = card_tools.board_to_street(board)

    if street == settings.RIVER:
        out = _compute_buckets_river(board, buckets)
    elif street in _GLOBAL_STREETS:
        if scheme == 'global':
            out = _compute_buckets_global(board, buckets, street)
        else:
            # Deliberately NOT via _compute_buckets_global: that path prefers
            # the persisted {street}_bucket_table.pt, which stores centroid
            # assignments and would silently answer with the global scheme's
            # buckets under a different scheme's name.
            out = _compute_buckets_coverage(board, street, scheme)
    else:
        out = _compute_buckets_preflop(buckets)

    _cache_put((board_key, scheme), out)
    return out.clone()


def _compute_buckets_coverage(board: torch.Tensor, street: int,
                              scheme: str) -> torch.Tensor:
    """Full-coverage assignment modes (see buckets/coverage_modes.py)."""
    from deepstack.buckets import coverage_modes

    # A precomputed table for THIS scheme, when present, is exact and turns a
    # ~105 ms per-board computation into a lookup. Training streams every
    # board in the corpus once per epoch, so this is the difference between
    # hours and minutes.
    buckets = torch.full((card_tools.HAND_COUNT,), -1, dtype=torch.long)
    looked_up = _table_lookup(board, street, buckets, scheme)
    if looked_up is not None:
        return looked_up.to(torch.long).cpu()

    if scheme == 'perboard':
        # Per-board k-means, clusters relabelled by mean hand strength.
        # Beats the global clustering on both axes it is judged by: floor
        # 0.0305 vs 0.0529 and 221 buckets per board vs 83, with cross-board
        # consistency 0.9916 measured on ALL board pairs where the global
        # scheme only qualifies on 57% of them.
        from deepstack.buckets import perboard
        out = perboard.perboard_kmeans_buckets(board, BUCKET_COUNT)
    elif scheme == 'rank':
        out = coverage_modes.rank_buckets(board, BUCKET_COUNT)
    else:
        out = coverage_modes.balanced_buckets(board, BUCKET_COUNT,
                                              load_centroids(street))
    return out.to(torch.long).cpu()



def _compute_buckets_river(board: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
    strengths = evaluator.batch_hand_strength(board).detach().cpu().numpy()
    mask = card_tools.get_possible_hand_indexes(board).cpu().numpy()
    valid_idx = np.where(mask > 0)[0]
    if len(valid_idx) == 0:
        return buckets

    features = strengths[valid_idx].reshape(-1, 1).astype(np.float32)
    n_buckets = min(BUCKET_COUNT, len(valid_idx))
    labels = _kmeans_emd_impl(features, n_buckets)
    buckets[torch.from_numpy(valid_idx)] = torch.from_numpy(labels.astype(np.int64))
    return buckets



def _enumerate_future_complete_boards(board: torch.Tensor) -> list[torch.Tensor]:
    board = card_tools.canonicalize_board(board)
    street = card_tools.board_to_street(board)
    if street == settings.TURN:
        return [card_tools.canonicalize_board(b) for b in card_tools.get_next_round_boards(board)]
    if street != settings.FLOP:
        raise ValueError('expected flop or turn board')

    used = set(board.tolist())
    available = [c for c in range(settings.card_count) if c not in used]
    all_pairs = list(combinations(available, 2))
    if len(all_pairs) > _FLOP_BUCKET_SAMPLE_CAP:
        seed = abs(hash(tuple(int(x) for x in board.tolist()))) % (2**31)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(all_pairs), size=_FLOP_BUCKET_SAMPLE_CAP, replace=False)
        all_pairs = [all_pairs[i] for i in sorted(idx.tolist())]

    return [card_tools.canonicalize_board(torch.tensor([*board.tolist(), c1, c2], dtype=torch.long))
            for c1, c2 in all_pairs]



def _compute_buckets_global(board: torch.Tensor, buckets: torch.Tensor,
                            street: int) -> torch.Tensor:
    """Assign each valid hand to its NEAREST global centroid (board-consistent).

    Uses the persisted canonical bucket table when available (O(1) lookup,
    built by scripts/build_bucket_tables.py); otherwise computes the equity
    CDF features directly (slow path, ~0.3s per turn board)."""
    # The persisted table stores CDF-feature assignments. With blocker
    # features switched on the table would silently win over the blocker
    # assignment (the direct path's dim guard never fires because features
    # are never built), so the table must be bypassed for that experiment.
    if not int(os.environ.get('DEEPSTACK_BLOCKER_FEATS', '0')):
        looked_up = _table_lookup(board, street, buckets)
        if looked_up is not None:
            return looked_up
    return _compute_buckets_global_direct(board, buckets, street)


def _compute_buckets_global_direct(board: torch.Tensor, buckets: torch.Tensor,
                                   street: int) -> torch.Tensor:
    """Direct CDF-feature computation (used by the table builder itself)."""
    mask_np = card_tools.get_possible_hand_indexes(board).cpu().numpy()
    valid_idx = np.where(mask_np > 0)[0]
    if len(valid_idx) == 0:
        return buckets

    cdfs = build_features(board, valid_idx)
    centroids = load_centroids(street)
    if centroids.shape[1] != cdfs.shape[1]:
        raise ValueError(
            f"centroid feature dim {centroids.shape[1]} != current feature dim "
            f"{cdfs.shape[1]} for street {street}; re-fit centroids "
            f"(scripts/fit_buckets.py).")
    labels = _assign_nearest(cdfs, centroids)
    buckets[torch.from_numpy(valid_idx)] = torch.from_numpy(labels.astype(np.int64))
    return buckets


def _sample_fit_boards(street: int, n_boards: int,
                       rng: np.random.RandomState) -> list[torch.Tensor]:
    num_cards = settings.board_cards_cumulative[street]
    boards, seen = [], set()
    while len(boards) < n_boards:
        cards = tuple(sorted(rng.choice(settings.card_count, size=num_cards,
                                        replace=False).tolist()))
        if cards in seen:
            continue
        seen.add(cards)
        boards.append(card_tools.canonicalize_board(
            torch.tensor(cards, dtype=torch.long)))
    return boards


def enumerate_canonical_boards(street: int) -> list[torch.Tensor]:
    """All boards for a street, one representative per suit-isomorphism class.

    Suit-permuted boards yield identical equity-CDF feature multisets, so this
    is the complete, non-redundant board set for fitting (1755 flops, far fewer
    than the 22,100 raw flops). Guarantees 100% texture coverage with no waste.
    """
    if street not in _GLOBAL_STREETS:
        raise ValueError(
            f"canonical enumeration only applies to streets {_GLOBAL_STREETS}, "
            f"got {street}")
    num_cards = settings.board_cards_cumulative[street]
    seen, boards = set(), []
    for combo in combinations(range(settings.card_count), num_cards):
        key = card_tools.suit_canonical_key(torch.tensor(combo, dtype=torch.long))
        if key in seen:
            continue
        seen.add(key)
        boards.append(torch.tensor(key, dtype=torch.long))
    return boards


def fit_global_buckets(street: int, n_boards: int = 200,
                       max_fit_points: int = 80000, k: int = None,
                       max_iters: int = _KMEANS_MAX_ITERS,
                       seed: int = _KMEANS_SEED, save: bool = True,
                       verbose: bool = True,
                       all_canonical: bool = False) -> np.ndarray:
    """Fit the global k-means centroids for a street and (optionally) persist them.

    Features are pooled equity-distribution CDFs over many (board, hand) pairs,
    matching the paper's "earth mover's distance over hand-strength-like
    features". Centroids are saved to ``centroids_path(street)`` so every
    data-generation worker and inference run share identical clusters.
    """
    if street not in _GLOBAL_STREETS:
        raise ValueError(
            f"global buckets only apply to streets {_GLOBAL_STREETS}, got {street}")
    k = k or BUCKET_COUNT
    rng = np.random.RandomState(seed)
    if all_canonical:
        boards = enumerate_canonical_boards(street)
        if verbose:
            print(f'  enumerated {len(boards)} canonical boards '
                  f'(suit-isomorphism classes)', flush=True)
    else:
        boards = _sample_fit_boards(street, n_boards, rng)

    feats = []
    for i, b in enumerate(boards):
        mask_np = card_tools.get_possible_hand_indexes(b).cpu().numpy()
        valid_idx = np.where(mask_np > 0)[0]
        if len(valid_idx) == 0:
            continue
        feats.append(build_features(b, valid_idx))
        if verbose and (i + 1) % 20 == 0:
            print(f'  [{i + 1}/{len(boards)}] boards featurized', flush=True)

    X = np.concatenate(feats, axis=0).astype(np.float32)
    if X.shape[0] > max_fit_points:
        sel = rng.choice(X.shape[0], size=max_fit_points, replace=False)
        X = X[sel]

    if verbose:
        print(f'  fitting k-means: {X.shape[0]} vectors, k={k}, '
              f'dim={X.shape[1]}', flush=True)
    centroids = _kmeans_emd_fit(X, k, max_iters=max_iters, seed=seed)

    if save:
        os.makedirs(settings.bucket_directory, exist_ok=True)
        path = centroids_path(street)
        np.savez(path, centroids=centroids,
                 n_bins=np.array([centroids.shape[1]]),
                 k=np.array([k]), seed=np.array([seed]))
        reset_centroid_cache()
        if verbose:
            print(f'  saved centroids {centroids.shape} -> {path}', flush=True)
    return centroids



def _blocker_feats(board: torch.Tensor, valid_indices: np.ndarray) -> np.ndarray:
    """How much of each strength decile of the opponent range a hand removes.

    Hands with IDENTICAL equity CDFs still differ in counterfactual value —
    measured: their true CFVs spread by 0.0468 of the pot at the median, which
    is the same order as the entire bucketing floor. The difference is card
    removal: holding two cards deletes part of the opponent's range, and
    deleting strong hands is worth more than deleting weak ones. The CDF
    features cannot see this, so no number of buckets separates such hands.
    """
    strengths = evaluator.batch_hand_strength(board).detach().cpu().numpy()
    mask = card_tools.get_possible_hand_indexes(board).cpu().numpy() > 0
    opp = np.where(mask)[0]
    decile = np.clip((strengths[opp] * 10).astype(np.int64), 0, 9)
    hands = card_tools.get_hand_cards_tensor().numpy()
    out = np.zeros((len(valid_indices), 10), dtype=np.float32)
    o1, o2 = hands[opp, 0], hands[opp, 1]
    for i, h in enumerate(valid_indices):
        c1, c2 = hands[h]
        blocked = (o1 == c1) | (o2 == c1) | (o1 == c2) | (o2 == c2)
        for d in range(10):
            out[i, d] = blocked[decile == d].sum()
    peak = out.max()
    return out / peak if peak > 0 else out


def build_features(board: torch.Tensor, valid_indices: np.ndarray,
                   with_blockers: bool = None) -> np.ndarray:
    """Clustering features: equity CDF, optionally plus the blocker signature."""
    if with_blockers is None:
        with_blockers = bool(int(os.environ.get('DEEPSTACK_BLOCKER_FEATS', '0')))
    cdf = _build_strength_cdfs(board, valid_indices)
    if not with_blockers:
        return cdf
    return np.hstack([cdf, _blocker_feats(board, valid_indices) * 0.5]).astype(np.float32)


def _build_strength_cdfs(board: torch.Tensor, valid_indices: np.ndarray,
                         n_bins: int = _N_HIST_BINS) -> np.ndarray:
    full_boards = _enumerate_future_complete_boards(board)
    n_hands = len(valid_indices)
    histograms = np.zeros((n_hands, n_bins), dtype=np.float64)
    counts = np.zeros(n_hands, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    for full_board in full_boards:
        strengths = evaluator.batch_hand_strength(full_board).detach().cpu().numpy()
        playable = strengths[valid_indices] > 0
        vals = strengths[valid_indices]
        bin_idx = np.clip(np.searchsorted(bins[1:], vals, side='right'), 0, n_bins - 1)
        playable_where = np.where(playable)[0]
        np.add.at(histograms, (playable_where, bin_idx[playable_where]), 1.0)
        counts[playable_where] += 1.0

    nonzero = counts > 0
    histograms[nonzero] /= counts[nonzero, None]
    return np.cumsum(histograms, axis=1).astype(np.float32)



def _kmeans_emd_impl(features: np.ndarray, k: int,
                     max_iters: int = _KMEANS_MAX_ITERS,
                     seed: int = _KMEANS_SEED) -> np.ndarray:
    n = features.shape[0]
    if n <= k:
        return np.arange(n, dtype=np.int32)

    rng = np.random.RandomState(seed)
    centroids = _kmeanspp_init(features, k, rng)
    labels = np.zeros(n, dtype=np.int32)

    for _ in range(max_iters):
        new_labels = _assign_nearest(features, centroids)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = features[labels == j]
            if len(members) > 0:
                centroids[j] = np.median(members, axis=0)

    return labels



def _kmeans_emd_fit(features: np.ndarray, k: int,
                    max_iters: int = _KMEANS_MAX_ITERS,
                    seed: int = _KMEANS_SEED) -> np.ndarray:
    """Like ``_kmeans_emd_impl`` but returns the fitted (k, n_features) centroids."""
    n, d = features.shape
    rng = np.random.RandomState(seed)
    if n <= k:
        centroids = np.zeros((k, d), dtype=np.float32)
        centroids[:n] = features
        if n < k:
            centroids[n:] = features[rng.randint(n, size=k - n)]
        return centroids

    centroids = _kmeanspp_init(features, k, rng)
    labels = np.full(n, -1, dtype=np.int32)
    for _ in range(max_iters):
        new_labels = _assign_nearest(features, centroids)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            members = features[labels == j]
            if len(members) > 0:
                centroids[j] = np.median(members, axis=0)
    return centroids.astype(np.float32)



def _kmeanspp_init(features: np.ndarray, k: int,
                   rng: np.random.RandomState) -> np.ndarray:
    n, d = features.shape
    centroids = np.zeros((k, d), dtype=np.float32)
    centroids[0] = features[rng.randint(n)]
    min_dists = np.full(n, np.inf, dtype=np.float32)

    for i in range(1, k):
        new_dists = np.abs(features - centroids[i - 1]).mean(axis=1)
        np.minimum(min_dists, new_dists, out=min_dists)
        probs = min_dists ** 2
        total = probs.sum()
        probs = probs / total if total > 0 else np.ones(n, dtype=np.float32) / n
        centroids[i] = features[rng.choice(n, p=probs)]

    return centroids



def _assign_nearest(features: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial.distance import cdist
        dists = cdist(features, centroids, metric='cityblock')
    except ImportError:
        n = features.shape[0]
        chunk = 256
        dists = np.empty((n, centroids.shape[0]), dtype=np.float32)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            dists[start:end] = np.abs(
                features[start:end, None, :] - centroids[None, :, :]
            ).sum(axis=2)
    return dists.argmin(axis=1).astype(np.int32)



def _compute_buckets_preflop(buckets: torch.Tensor) -> torch.Tensor:
    hands = card_tools.get_hand_cards_tensor()
    c1 = hands[:, 0]
    c2 = hands[:, 1]
    r1 = c1 // 4
    r2 = c2 // 4
    s1 = c1 % 4
    s2 = c2 % 4

    hi = torch.max(r1, r2)
    lo = torch.min(r1, r2)
    is_pair = r1 == r2
    is_suited = s1 == s2

    pair_id = r1
    suited_id = 13 + hi * (hi - 1) // 2 + lo
    offsuit_id = 13 + 78 + hi * (hi - 1) // 2 + lo

    buckets[:] = torch.where(is_pair, pair_id,
                             torch.where(is_suited, suited_id, offsuit_id))
    return buckets
