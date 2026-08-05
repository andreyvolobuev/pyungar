# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python implementation of the DeepStack algorithm for No-Limit Texas Hold'em (heads-up). Uses continual re-solving with depth-limited lookahead and neural networks to approximate counterfactual values at street boundaries.

Game setup: SB=50, BB=100, stack=20,000 (200 BB).

## Setup

```bash
cd deepstack_nlhe
source venv/bin/activate
pip install -r requirements.txt
```

Device auto-detected (CUDA > MPS > CPU). Override with `DEEPSTACK_DEVICE` env var.

## Commands

### Training pipeline (bottom-up: Turn -> Flop -> Auxiliary)

```bash
# Full pipeline:
bash scripts/train_all.sh

# One-time: fit the GLOBAL bucket centroids (the bucketing model). Persisted in
# data/buckets/; re-run only if you change the bucketing scheme.
python scripts/fit_buckets.py --street turn
python scripts/fit_buckets.py --street flop

# Step by step (turn/flop generation writes RAW *.raw.pt; bucketize before training):
python scripts/generate_turn_data.py --count 100000        # Step 1: solve (exact to river) → raw
python scripts/bucketize_samples.py --street turn          # Step 1b: raw → trainable tensors
python scripts/train_turn_network.py --epochs 350          # Step 2
python scripts/generate_flop_data.py --count 50000         # Step 3: uses turn NN (needs turn centroids) → raw
python scripts/bucketize_samples.py --street flop          # Step 3b: raw → trainable tensors
python scripts/train_flop_network.py --epochs 350          # Step 4
python scripts/generate_aux_data.py --count 1000000        # Step 5: uses flop NN, 169 buckets (bucketed directly)
python scripts/train_aux_network.py --epochs 350           # Step 6
```

Data generation supports `--workers N` for parallel generation (0 = auto-detect).
Raw samples accumulate across runs as numbered `*.raw.pt` batch files; bucketize
turns them into the `*.inputs.pt/.targets.pt/.mask.pt` that training loads.

**Bucketing is a single GLOBAL k-means clustering per street** (turn/flop),
fit once and persisted in `data/buckets/`. Every board assigns hands to the
nearest global centroid, so bucket index `b` means the same strategic cluster
on every board — required because the value network has no board input. (River
uses per-board k-means; it is only an in-solve abstraction with no NN. Preflop
uses 169 fixed hand types.)

### Playing

```bash
python scripts/play.py --mode human --hands 10       # Human vs bot, terminal
python scripts/play.py --mode selfplay --hands 100   # Bot vs bot
python scripts/run_acpc_client.py --server localhost --port 48777

# Browser table: two processes, bot first
python scripts/run_bot_server.py                     # solver, :8777
python scripts/run_web_ui.py                         # UI, :8080
```

### Verification

```bash
python -m pytest tests/ -q
```

251 pass. Six are known-broken and predate the current work:
`test_cfr_iter_overrides::test_defaults_table_s3`,
`test_next_round_disk_cache` (1 failure + 2 errors), `test_bucket_table` (2 errors).

## Architecture

### Layout

`deepstack/` is the library and nothing in it is run directly; `scripts/` holds
every entry point. Dependencies run one way, top to bottom:

```
deepstack/
├── settings.py     game rules, CFR config, NN shape, paths, device
├── cards/          card_tools · evaluator · range_generator
├── solver/         bet_sizing · tree_builder · terminal_equity · lookahead
│                   cfrd_gadget · resolving · continual_resolving
├── native/         the C/Metal solver: sources, ctypes bridge, build.sh
├── buckets/        bucketer · bucket_conversion
├── nets/           net_builder · value_nn · next_round_value · auxiliary_value
├── datagen/        data_generation · batched_* · verify_samples
├── training/       train · make_valid_split · plot_loss
├── play/           player (DeepStackPlayer) · game_manager · acpc_client
└── services/bot/   HTTP bot service     services/webui/  browser table
scripts/            entry points        bench/  ad-hoc measurements
```

### Core data flow during play

`DeepStackPlayer.act()` -> `ContinualResolving` -> `Resolving` -> `Lookahead` (CFR) -> `TerminalEquity` (leaf payoffs) + `NextRoundValue`/`AuxiliaryValue` (NN at street boundaries)

### Key modules

- **settings** — All parameters in one place: game rules, CFR iterations, NN architecture, bet sizing, paths, cache sizes
- **cards.card_tools** — 52 cards (card//4=rank, card%4=suit), 1326 hands. Vectorized PyTorch ops
- **solver.tree_builder** — Sparse lookahead tree with Node class. Dynamic bet sizing per street/action count (Paper Table S3)
- **solver.lookahead** — Iterative CFR on game tree. Bucket abstractions, per-board terminal equity, LRU caches
- **solver.cfrd_gadget** — CFR-D gadget for opponent range recovery (blend b=0.9)
- **solver.resolving** — Re-solving API. Auto depth-limit when NN provided; turn solving extends through river (no NN)
- **solver.continual_resolving** — Tracks opponent range/CFVs across decisions. Uses auxiliary NN in skipped preflop CFR iters, exact flop NN enumeration in averaged iters
- **native.cfr_bridge** — ctypes bridge to libcfr. Optional: lookahead falls back to Python when it is missing
- **buckets.bucketer** — K-means with EMD. Turn/Flop: ONE global clustering (1000 centroids) fit over (board,hand) CDF features, persisted in `data/buckets/`, assigned per-board by nearest centroid (board-consistent indices). River: per-board 1D on equity (in-solve abstraction only, no NN). Preflop: 169 hand types. Fit via `scripts/fit_buckets.py`.
- **nets.net_builder** — 7x500 hidden layers, PReLU, zero-sum output. No BatchNorm. MaskedHuberLoss
- **nets.value_nn** — Inference wrapper. Handles bucketing, range conversion, pot normalization (pot/20000)
- **nets.next_round_value** — NN-based CFV at street boundary (output * pot_size)
- **nets.auxiliary_value** — Preflop CFV via 169 hand types. Drop-in for NextRoundValue
- **datagen.data_generation** — Random situations solved by CFR. Custom pot sampling (5-interval distribution from paper)
- **training.train** — Adam + MaskedHuberLoss. LR: 0.001 -> 0.0001 at epoch 200
- **services/bot** — HTTP `/v1/decision`; the client owns the game, the service owns the solve
- **services/webui** — Browser table; owns the game and calls the bot over that same public protocol

### Training order matters

There is no river NN. Turn solving is exact (plays through river). Networks are trained bottom-up:
1. Turn NN (1000 buckets) — trained on exact river solutions
2. Flop NN (1000 buckets) — trained using turn NN at boundary
3. Auxiliary NN (169 buckets) — trained using flop NN, preflop hand types

### Data paths

- `data/models/` — Trained NN checkpoints (best.pt, value_net.pt, epoch_N.pt)
- `data/train_samples/` — Training data batches (accumulate across runs)
- `data/buckets/` — Bucket mapping files
- `data/models/{street}_training_log.csv` — Training metrics

## Key conventions

- Everything runs from `deepstack_nlhe/` as working directory — `settings` resolves `data/` relatively, so another CWD silently looks in the wrong place
- Import by full path (`from deepstack.solver import lookahead`). `deepstack/__init__.py` stays empty: every subpackage imports `settings`, so an eager import there closes a cycle
- Pot normalization: `pot / 20000` (stack-relative) everywhere
- CFR skip iterations: early iters use NN approximation, final averaged iters use exact computation
- Zero-sum constraint enforced in NN output layer (P1 + P2 = 0)
- Bet sizes are integers (chip amounts), not floats
