import os
import torch

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def _select_device():
    forced = os.environ.get('DEEPSTACK_DEVICE')
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


device = _select_device()
dtype = torch.float32

# ---------------------------------------------------------------------------
# Game — No-Limit Texas Hold'em
# ---------------------------------------------------------------------------
suit_count = 4
rank_count = 13
card_count = suit_count * rank_count  # 52

hand_card_count = 2
player_count = 2

streets_count = 4
board_cards_per_street = [0, 3, 1, 1]  # pre-flop, flop, turn, river
board_cards_cumulative = [0, 3, 4, 5]

# DeepStack paper setup: SB=50, BB=100, stack=20000 (200 BB)
small_blind = 50
big_blind = 100
stack = 20000

# ---------------------------------------------------------------------------
# Street indices
# ---------------------------------------------------------------------------
PREFLOP = 0
FLOP = 1
TURN = 2
RIVER = 3

# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------
class NodeType:
    terminal_fold = -2
    terminal_call = -1
    chance_node = 0
    inner_node = 1


# ---------------------------------------------------------------------------
# Action ids
# ---------------------------------------------------------------------------
class Actions:
    fold = -2
    ccall = -1  # check or call


# ---------------------------------------------------------------------------
# Player ids
# ---------------------------------------------------------------------------
class Players:
    chance = 0
    P1 = 1
    P2 = 2


# ---------------------------------------------------------------------------
# Bet sizing — DeepStack sparse action sets (Table S3)
# Fold, call/check, and all-in are always available. These lists specify the
# extra pot-fraction bet sizes considered on each lookahead layer.
# ---------------------------------------------------------------------------
bet_sizing_default = [1.0]  # remaining actions: pot-sized bet

bet_sizing_first_action = {
    PREFLOP: [0.5, 1.0],
    FLOP: [0.5, 1.0],
    TURN: [0.5, 1.0],
    RIVER: [0.5, 1.0, 2.0],
}

bet_sizing_second_action = {
    PREFLOP: [0.5, 1.0, 2.0],  # Table S3: F, C, ½P, P, 2P, A
    FLOP: [1.0],
    TURN: [1.0],
    RIVER: [0.5, 1.0, 2.0],
}

# ---------------------------------------------------------------------------
# CFR parameters (Table S3)
# ---------------------------------------------------------------------------
cfr_iters = {
    PREFLOP: 1000,
    FLOP: 1000,
    TURN: 1000,
    RIVER: 2000,
}

cfr_skip_iters = {
    PREFLOP: 980,
    FLOP: 500,
    TURN: 500,
    RIVER: 1000,
}

_STREET_BY_NAME = {'preflop': PREFLOP, 'flop': FLOP, 'turn': TURN, 'river': RIVER}


def apply_cfr_iter_overrides(spec) -> None:
    """Override CFR iteration counts at launch. Defaults stay Table S3.

    spec: int/'800' (all streets) or 'turn=500,river=1500' (per street).
    Each street's omitted-iteration count keeps its Table S3 ratio
    (pre-flop skips 98%, other streets 50%), clamped to [0, iters-1].
    """
    if spec is None or spec == '':
        return
    items = []
    if isinstance(spec, int):
        items = [(s, spec) for s in cfr_iters]
    else:
        for part in str(spec).split(','):
            part = part.strip()
            if not part:
                continue
            if '=' in part:
                name, val = part.split('=', 1)
                street = _STREET_BY_NAME.get(name.strip().lower())
                if street is None:
                    raise ValueError(f'Unknown street {name!r} in --cfr-iters '
                                     f'(use {sorted(_STREET_BY_NAME)})')
                items.append((street, int(val)))
            else:
                items.extend((s, int(part)) for s in cfr_iters)
    for street, iters in items:
        if iters < 1:
            raise ValueError(f'--cfr-iters must be >= 1, got {iters}')
        ratio = cfr_skip_iters[street] / cfr_iters[street]
        cfr_iters[street] = iters
        cfr_skip_iters[street] = min(max(int(round(iters * ratio)), 0), iters - 1)

# ---------------------------------------------------------------------------
# Neural network architecture
# ---------------------------------------------------------------------------
# One switch for the bucket count, read by the table builder, the bucketize
# step, training and inference alike. Data bucketized at one count and a
# network built for another produce shapes that do not even match, so a
# single source of truth is the only safe arrangement.
bucket_count = int(os.environ.get('DEEPSTACK_BUCKET_COUNT', 1000))
aux_bucket_count = 169

# How turn/flop hands are ASSIGNED to those buckets. One switch, read by both
# the bucketize step and inference (both go through bucketer.compute_buckets),
# because the two silently produce meaningless output if they disagree: the
# network's bucket indices would mean different hand sets in training and in
# play, with no error anywhere.
#   'global'   nearest global k-means centroid — today's behaviour, and what
#              every trained checkpoint in data/models was bucketized under.
#   'rank'     equal-population strength quantiles per board; every board
#              reaches all `bucket_count` buckets (measured 46-98 of 1000 for
#              'global', up to 117 hands sharing one value).
#   'balanced' nearest centroid under a per-bucket quota; full coverage too,
#              but measurably worse cross-board consistency than 'rank'
#              (0.9663 vs 0.9920 mean Pearson) — a documented negative result.
# River (per-board k-means) and preflop (169 fixed hand types) are unaffected:
# neither feeds a cross-board value network.
bucket_scheme = os.environ.get('DEEPSTACK_BUCKET_SCHEME', 'global')
bucket_schemes = ('global', 'rank', 'balanced', 'perboard')
nn_hidden_layers = 7
nn_hidden_size = 500

# ---------------------------------------------------------------------------
# Neural network training
# ---------------------------------------------------------------------------
train_batch_size = 1000
learning_rate = 0.001
lr_drop_epoch = 200
lr_drop_factor = 0.1
epoch_count = 350
save_epoch = 10

# ---------------------------------------------------------------------------
# Data generation scale
# Paper values: turn=10M, flop=1M, auxiliary=10M.
# The defaults below are intentionally much smaller for development only.
# ---------------------------------------------------------------------------
turn_data_count = 100_000
flop_data_count = 50_000
aux_data_count = 1_000_000

valid_ratio = 0.1

gen_batch_size = 256

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
data_directory = 'data/'
model_directory = 'data/models/'
train_data_directory = 'data/train_samples/'
bucket_directory = 'data/buckets/'
# Where the FROZEN validation-basename lists live ({street}_valid_basenames.txt,
# committed to the repo). They — not any {street}_valid_*.raw.pt glob — define
# the held-out split; see data_generation.resolve_raw_split. Kept in sync by
# hand with deepstack/training/make_valid_split.py's --list-dir default, which
# stays a literal because that script is runnable standalone.
valid_basenames_directory = 'data/turn_work/'
cache_directory = 'data/cache/'  # derived artifacts (safe to delete)

# ---------------------------------------------------------------------------
# Caches / canonical public-state representation
# ---------------------------------------------------------------------------
preflop_cache_max_size = 4096
# NN boundary batching: max (node x board) rows processed per chunk in
# NextRoundValue.get_value_batch. 49-board postflop boundaries always fit one
# chunk; the 22100-flop preflop boundary is chunked to bound peak memory.
next_round_value_max_batch_rows = 200_000
terminal_equity_cache_max_size = 128
lookahead_bucket_cache_max_size = 512
lookahead_bucket_te_cache_max_size = 256
next_round_value_cache_max_size = 128
bucket_conversion_cache_max_size = 256
# Board -> bucket-assignment cache. 256 is right for play, where a hand visits
# a handful of boards. Training streams every board in the corpus once per
# epoch (16,432 for turn), so at 256 the cache thrashes and every board costs
# a full recompute — measured 105 ms cold vs 0 ms warm. Holding all of them
# costs about 174 MB, so raise it via DEEPSTACK_BUCKET_CACHE for training runs.
bucket_cache_max_size = int(os.environ.get('DEEPSTACK_BUCKET_CACHE', 256))

# Aliases kept for compatibility with earlier patch names
bucket_board_cache_max_size = lookahead_bucket_cache_max_size
bucket_te_cache_max_size = lookahead_bucket_te_cache_max_size

# ---------------------------------------------------------------------------
# Opponent range warm start (Supplement, "Opponent range warm-start")
# ---------------------------------------------------------------------------
warm_start_b = 0.9

# ---------------------------------------------------------------------------
# Data-generation acceleration
# ---------------------------------------------------------------------------
turn_board_sampling = 'random'
turn_board_shuffle_each_cycle = True
turn_board_samples_per_unique = 1

# Benchmark results (M4 Max, March 2026):
#   Turn: ~122s/sample (1 worker CPU), ~23s/sample effective (8 workers)
#   Sweet spot: 8 workers on 16-core Apple Silicon (memory bandwidth limit)
#   Scaling: 3.2x (4w), 5.3x (8w), 5.1x (12w — worse than 8w)
#   Bottleneck: Python loop overhead (42%), NOT tensor compute (19%)
#   GPU (MPS) gives only ~8% per-sample improvement; irrelevant for multi-worker
