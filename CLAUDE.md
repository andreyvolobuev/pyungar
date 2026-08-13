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
#   ...or skip 1b and stream: --raw bucketizes per mini-batch instead
#   (required above 1000 buckets — materialized is 187.8 GiB at k=4000)
python scripts/generate_flop_data.py --count 50000         # Step 3: uses turn NN (needs turn centroids) → raw
python scripts/bucketize_samples.py --street flop          # Step 3b: raw → trainable tensors
python scripts/train_flop_network.py --epochs 350          # Step 4
python scripts/generate_aux_data.py --count 1000000        # Step 5: uses flop NN, 169 buckets (bucketed directly)
python scripts/train_aux_network.py --epochs 350           # Step 6
```

Data generation supports `--workers N` for parallel generation (0 = auto-detect).
Raw samples accumulate across runs as `*.raw.pt` batch files; bucketize
turns them into the `*.inputs.pt/.targets.pt/.mask.pt` that training loads.

**Bucketing is a single GLOBAL k-means clustering per street** (turn/flop),
fit once and persisted in `data/buckets/`. Every board assigns hands to the
nearest global centroid, so bucket index `b` means the same strategic cluster
on every board — required because the value network has no board input. (River
uses per-board k-means; it is only an in-solve abstraction with no NN. Preflop
uses 169 fixed hand types.)

#### The train/valid split lives in a frozen basename list

Every raw file is written as `{street}_train_*.raw.pt` — `scripts/gen_turns_queue.py`
writes ONE FILE PER BOARD (`turn_train_<boardstring>.raw.pt`, ~16,432 of them,
~128 rows each); the older batched generator wrote numbered chunks. **There are
no `{street}_valid_*.raw.pt` files and nothing ever creates any.**

`deepstack/training/make_valid_split.py` holds the validation set out one step
later, by RENAMING the bucketized triples whose basenames are listed in the
committed frozen file `data/turn_work/{street}_valid_basenames.txt` (105
basenames for turn, 8 for flop). The list is committed so loss-vs-N points stay
apples-to-apples across machines and retrains.

Anything that needs the held-out RAW samples must therefore redo that basename
match — use `data_generation.resolve_raw_split(data_dir, street)`, the shared
helper the bench, `--raw` training and the inventory all go through. Globbing
`{street}_valid_*.raw.pt` silently finds nothing.

#### Bucket assignment scheme (`settings.bucket_scheme`)

One switch decides how turn/flop hands are ASSIGNED to buckets, read by both
the bucketize step and inference (both go through `bucketer.compute_buckets`):

| value | meaning |
| --- | --- |
| `global` (default) | nearest global centroid — what every current checkpoint was trained under |
| `rank` | equal-population strength quantiles; every board reaches all 1000 buckets |
| `balanced` | nearest centroid under a per-bucket quota; full coverage, measurably worse cross-board consistency — a documented negative result |

Set it in `settings.py` or with `DEEPSTACK_BUCKET_SCHEME=rank` (the env var
also propagates into data-generation and bucketize worker processes, which
re-import settings from scratch).

**Risk to know before retraining:** data bucketized under one scheme and
inference run under another produces well-formed, completely meaningless
output, with no error anywhere. The bucket indices simply mean different hand
sets. `scripts/bucketize_samples.py --bucket-scheme` prints the scheme it used
and warns about this; nothing downstream can detect the mismatch.

### Playing

```bash
python scripts/play.py --mode human --hands 10       # Human vs bot, terminal
python scripts/play.py --mode selfplay --hands 100   # Bot vs bot
python scripts/run_acpc_client.py --server localhost --port 48777

# Browser table: two processes, bot first
python scripts/run_bot_server.py                     # solver, :8777
python scripts/run_web_ui.py                         # UI, :8080
```

### Measuring the bot

```bash
# What the abstraction discards, per scheme, without training anything.
# Scores the frozen held-out raw samples; needs the raw corpus restored.
PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn \
    --samples 400 --schemes baseline,rank1000,balanced1000

# THE net quality number: card-space error of a checkpoint on held-out raw
# samples (floor / TOTAL / range-weighted wTOTAL — judge by wTOTAL; bucket
# valid loss mis-ranked the winner twice). 'a.pt+b.pt' scores an ensemble;
# --all-files scores a scratch dir of freshly generated samples, the only
# data held out w.r.t. nets trained before the split was frozen.
PYTHONPATH=. DEEPSTACK_DEVICE=cpu venv/bin/python bench/net_error.py \
    --street turn --samples 400 \
    --config old:data/models/turn_value_net.pt:global:1000

# Fixed strategy battery: range-weighted action frequencies at 6 spots,
# with audit-derived anchors. Seconds, not hands — head-to-head chip results
# at laptop hand counts are noise.
PYTHONPATH=. venv/bin/python scripts/run_battery.py --out baseline.json
PYTHONPATH=. venv/bin/python scripts/run_battery.py --compare baseline.json

# Read-only inventory of the raw corpus: sample/board counts per split, pot
# interval coverage, train/valid board leakage, centroid provenance.
PYTHONPATH=. venv/bin/python scripts/inventory_raw.py --street turn
```

### Verification

```bash
python -m pytest tests/ -q
```

325 pass, 1 xfail. Five are known-broken and predate the current work:
`test_next_round_disk_cache` (1 failure + 2 errors), `test_bucket_table`
(2 errors). The xfail is the conservative-mode python/native gap.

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
├── buckets/        bucketer · bucket_conversion · coverage_modes
├── eval/           abstraction (bucketing floor/coverage) · battery (fixed spots)
├── nets/           net_builder · value_nn · next_round_value · auxiliary_value
├── datagen/        data_generation · batched_* · verify_samples
├── training/       train · raw_dataset · make_valid_split · plot_loss
├── play/           player (DeepStackPlayer) · game_manager · acpc_client
└── services/bot/   HTTP bot service     services/webui/  browser table
scripts/            entry points        bench/  ad-hoc measurements
```

`deepstack/eval/__init__.py` stays empty for the same reason
`deepstack/__init__.py` does.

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
- **buckets.bucketer** — K-means with EMD. Turn/Flop: ONE global clustering (1000 centroids) fit over (board,hand) CDF features, persisted in `data/buckets/`, assigned per-board by nearest centroid (board-consistent indices). River: per-board 1D on equity (in-solve abstraction only, no NN). Preflop: 169 hand types. Fit via `scripts/fit_buckets.py`. `compute_buckets` honours `settings.bucket_scheme`; non-global schemes bypass the persisted `{street}_bucket_table.pt` (it encodes centroid assignments)
- **buckets.coverage_modes** — Full-coverage assignment: `rank_buckets` (strength quantiles) and `balanced_buckets` (quota'd centroids). Reached in production via `settings.bucket_scheme`, and directly by the bench
- **eval.abstraction** — What a bucketing scheme discards before any training: round-trip floor (card → bucket → card, pot units), per-board coverage, cross-board consistency. NOT comparable to the network's validation loss, which is measured in bucket space
- **eval.battery** — Fixed spots, range-weighted action frequencies, audit-derived anchors. `raise_state` derives each spot's no-limit legality state from its declared line
- **nets.net_builder** — 7x500 hidden layers, PReLU, zero-sum output. No BatchNorm. MaskedHuberLoss
- **nets.value_nn** — Inference wrapper. Handles bucketing, range conversion, pot normalization (pot/20000)
- **nets.next_round_value** — NN-based CFV at street boundary (output * pot_size)
- **nets.auxiliary_value** — Preflop CFV via 169 hand types. Drop-in for NextRoundValue
- **datagen.data_generation** — Random situations solved by CFR. Custom pot sampling (5-interval distribution from paper)
- **training.train** — Adam + MaskedHuberLoss. LR: 0.001 -> 0.0001 at epoch 200. `--raw` streams instead of loading pre-materialized tensors
- **training.raw_dataset** — `RawBucketDataset`: bucketizes raw samples per mini-batch, so the bucket count stops being capped by disk (46.9 GiB materialized at k=1000, 187.8 GiB at k=4000). `iter_epoch` is file-major — each raw file is read once per epoch, rows shuffled inside a window of files. Its equality with `data_generation._bucketize_one_file` (allclose 1e-5) is what makes the path trustworthy; keep that test
- **services/bot** — HTTP `/v1/decision`; the client owns the game, the service owns the solve
- **services/webui** — Browser table; owns the game and calls the bot over that same public protocol

### Training order matters

There is no river NN. Turn solving is exact (plays through river). Networks are trained bottom-up:
1. Turn NN (1000 buckets) — trained on exact river solutions
2. Flop NN (1000 buckets) — trained using turn NN at boundary
3. Auxiliary NN (169 buckets) — trained using flop NN, preflop hand types

### Data paths

- `data/models/` — Trained NN checkpoints (best.pt, value_net.pt, epoch_N.pt)
- `data/train_samples/` — Raw samples (`*.raw.pt`, tracked) and the bucketized tensors derived from them (gitignored). ~41.6 GiB for 2.1M turn samples; never regenerate them
- `data/buckets/` — Bucket mapping files
- `data/turn_work/` — Frozen validation basename lists, the canonical turn board list, the battery baseline
- `data/models/{street}_training_log.csv` — Training metrics

## Key conventions

- Everything runs from `deepstack_nlhe/` as working directory — `settings` resolves `data/` relatively, so another CWD silently looks in the wrong place
- Scripts and benches run as `PYTHONPATH=. venv/bin/python <path>` — the venv has no editable install
- Import by full path (`from deepstack.solver import lookahead`). `deepstack/__init__.py` stays empty: every subpackage imports `settings`, so an eager import there closes a cycle
- Pot normalization: `pot / 20000` (stack-relative) everywhere
- CFR skip iterations: early iters use NN approximation, final averaged iters use exact computation
- Zero-sum constraint enforced in NN output layer (P1 + P2 = 0)
- Bet sizes are integers (chip amounts), not floats
