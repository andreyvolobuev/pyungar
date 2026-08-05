# DeepStack NLHE

Python implementation of the [DeepStack](https://www.science.org/doi/10.1126/science.aam6960) algorithm for heads-up No-Limit Texas Hold'em poker. DeepStack was the first AI to defeat professional poker players in heads-up no-limit — a game with $10^{160}$ possible game states — by combining depth-limited lookahead with neural network value estimation and continual re-solving.

This project implements the full DeepStack pipeline: from training data generation through CFR solving, to neural network training, to real-time play.

**Game setup:** Heads-Up NLHE, SB=50, BB=100, Stack=20,000 (200 BB).

---

## Table of Contents

- [How DeepStack Works](#how-deepstack-works)
  - [The Problem with Poker](#the-problem-with-poker)
  - [Counterfactual Regret Minimization (CFR)](#counterfactual-regret-minimization-cfr)
  - [Depth-Limited Lookahead](#depth-limited-lookahead)
  - [Continual Re-Solving](#continual-re-solving)
  - [The Full Picture](#the-full-picture)
- [Architecture](#architecture)
  - [Neural Network](#neural-network)
  - [Training Pipeline](#training-pipeline)
  - [Hand Abstraction (Bucketing)](#hand-abstraction-bucketing)
- [Native C Extension](#native-c-extension)
  - [Why C?](#why-c)
  - [How It Works](#how-it-works)
  - [Building](#building)
  - [Validation](#validation)
- [Getting Started](#getting-started)
  - [Installation](#installation)
  - [Quick Start: Full Training Pipeline](#quick-start-full-training-pipeline)
- [Data Generation](#data-generation)
  - [Step 1: Turn Data](#step-1-turn-data)
  - [Step 2: Train Turn Network](#step-2-train-turn-network)
  - [Step 3: Flop Data](#step-3-flop-data)
  - [Step 4: Train Flop Network](#step-4-train-flop-network)
  - [Step 5: Auxiliary (Preflop) Data](#step-5-auxiliary-preflop-data)
  - [Step 6: Train Auxiliary Network](#step-6-train-auxiliary-network)
  - [Incremental Data Generation](#incremental-data-generation)
  - [Progressive Save](#progressive-save)
- [Playing](#playing)
  - [Interactive Mode](#interactive-mode)
  - [Human vs Bot](#human-vs-bot)
  - [Bot vs Bot](#bot-vs-bot)
  - [ACPC Protocol](#acpc-protocol)
  - [Python API](#python-api)
- [Benchmarking](#benchmarking)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [References](#references)

---

## How DeepStack Works

### The Problem with Poker

Poker is fundamentally different from games like chess or Go. In chess, both players see the entire board. In poker, each player holds private cards that the opponent cannot see. This makes poker a game of **imperfect information** — you must reason about what your opponent might hold, while they reason about what you might hold, creating an infinite regress of "I think that you think that I think..."

No-Limit Texas Hold'em has approximately $10^{160}$ possible game states (more than atoms in the observable universe). Even with abstraction, solving the full game is computationally intractable. Previous approaches pre-computed a strategy for the entire game using abstractions, then looked up actions from that fixed strategy during play. DeepStack takes a radically different approach.

### Counterfactual Regret Minimization (CFR)

At the core of DeepStack is **CFR+**, an iterative algorithm that finds Nash equilibrium strategies in zero-sum games. Here's how it works:

1. **Game Tree:** Build a tree of all possible actions from the current state. Each node represents a decision point: fold, call, or raise.

2. **Ranges:** Instead of considering specific cards, CFR works with **ranges** — probability distributions over all 1,326 possible two-card hands. Each player's range represents the probability of holding each possible hand, given the actions taken so far.

3. **Iteration Loop (1,000 times for turn, 2,000 for river):**
   - **Forward Pass:** Starting from the root, compute the current strategy from accumulated regrets using **regret matching** (each action's probability is proportional to its positive cumulative regret). Propagate both players' ranges down the tree — the acting player's range is weighted by their strategy.
   - **Terminal Evaluation:** At leaf nodes (fold or showdown), compute **counterfactual values (CFVs)** using the terminal equity matrix — a 1,326 x 1,326 matrix encoding the expected payoff of each hand vs each opponent hand.
   - **Backward Pass:** Propagate CFVs back up the tree. For decision nodes, the acting player's CFV is the strategy-weighted sum of children's CFVs. Update **regrets**: for each action, add the difference between that action's CFV and the node's overall CFV. Clamp negative regrets to zero (the "+" in CFR+).
   - **Average:** After a warmup period (skip_iters), accumulate the running average strategy and CFVs. This averaged strategy converges to a Nash equilibrium.

4. **Output:** The averaged strategy and CFVs represent an approximately optimal solution for the given situation.

The key insight of CFR is that by tracking regret — how much better each action would have been — and shifting the strategy toward actions with higher regret, the algorithm provably converges to a Nash equilibrium.

### Depth-Limited Lookahead

Building the full game tree from any point to the end of the hand is feasible for the river (last street), but exponentially expensive for earlier streets. A turn decision tree that extends through the river has ~48 chance children (one per possible river card), each spawning a full river decision subtree.

DeepStack solves this by using **depth-limited lookahead**: instead of solving to the end of the game, the tree is cut off at the next street boundary. At these "leaf" nodes, a **neural network** estimates the counterfactual values that would result from optimal play in the remaining streets.

For example, when solving a flop situation:
- Build a tree of flop actions only (fold, check, bet, raise)
- At nodes where the turn card would be dealt, stop the tree
- Query the **turn value network** to estimate the CFVs from that point onward
- Use these NN-estimated CFVs as if they were terminal values

This reduces the tree size from millions of nodes to hundreds, making real-time solving feasible.

**Exception:** Turn situations solve through the river exactly (no NN at the river boundary), because the river subtrees are small enough. This is per the paper: *"we did not use a neural network after the final river card, but instead solved to the end of the game."*

### Continual Re-Solving

During actual play, DeepStack doesn't pre-compute a strategy for the entire game. Instead, it **re-solves from scratch at every decision point:**

1. When it's DeepStack's turn to act, take the current game state (board cards, pot size, betting history).
2. Build a depth-limited lookahead tree from this state.
3. Run CFR for 1,000 iterations to find the optimal strategy.
4. Choose an action according to the computed strategy.
5. When new information arrives (opponent's action, new board card), update the opponent's estimated range using a **CFR-D gadget** and re-solve again.

This "continual re-solving" approach has a crucial advantage: DeepStack only needs to reason about the current game state, not the entire game. The neural networks provide the "intuition" about what happens in future streets, while CFR provides the strategic reasoning for the current decision.

### The Full Picture

Putting it all together:

```
During Training:
  1. Generate random poker situations (board, ranges, pot)
  2. Solve each situation exactly using CFR (thousands of iterations)
  3. Save RAW card-level solutions (board + ranges + CFVs + pot)
  4. Project into global bucket space (fixed clusters) — cheap, repeatable
  5. Train neural networks on (bucket situation → bucket CFV) mappings
  6. Train bottom-up: Turn NN → Flop NN → Auxiliary (Preflop) NN

During Play:
  1. Start of hand: use auxiliary NN for preflop decisions
  2. Flop: re-solve with depth-limited lookahead + turn NN
  3. Turn/River: re-solve exactly through the end of the game
  4. At each decision: run 1,000 CFR iterations in real-time
  5. Track opponent's range across decisions using CFR-D gadget
```

---

## Architecture

### Neural Network

The value network approximates counterfactual values at street boundaries.

```
Input (2*BC + 1):
  ├── P1 bucket range  (BC values, probability distribution)
  ├── P2 bucket range  (BC values, probability distribution)
  └── Pot size          (1 value, normalized: pot / 20,000)

Hidden Layers: 7 layers x 500 units, PReLU activation, no BatchNorm

Output (2*BC):
  ├── P1 bucket CFVs   (BC values)
  └── P2 bucket CFVs   (BC values, zero-sum adjusted: P1 + P2 = 0)
```

- **Post-flop networks** (turn, flop): BC = 1,000 buckets
- **Auxiliary network** (preflop): BC = 169 hand types (all strategically distinct preflop hands: 13 pairs + 78 suited + 78 offsuit)
- **Loss function:** MaskedHuberLoss (Smooth L1, ignoring invalid/blocked buckets)
- **Zero-sum constraint:** Enforced in the output layer — guarantees `EV_P1 + EV_P2 = 0` for every sample

### Training Pipeline

Networks are trained **bottom-up** — each network requires the one below it:

One-time before any turn/flop work: fit the global bucket centroids
(`python scripts/fit_buckets.py --street turn|flop`). Generation writes RAW
samples; run `bucketize_samples.py` to turn them into trainable tensors before
each train step.

| Step | Script | What It Does | Uses NN | Trains |
|------|--------|---|---|---|
| 1 | `generate_turn_data.py` | Solve turn situations through river (exact) → raw | None | — |
| 1b | `bucketize_samples.py --street turn` | Raw → bucketed (input, target, mask) | — | — |
| 2 | `train_turn_network.py` | Train on turn solutions | — | Turn NN (1000 buckets) |
| 3 | `generate_flop_data.py` | Solve flop situations with depth limit → raw | Turn NN | — |
| 3b | `bucketize_samples.py --street flop` | Raw → bucketed (input, target, mask) | — | — |
| 4 | `train_flop_network.py` | Train on flop solutions | — | Flop NN (1000 buckets) |
| 5 | `generate_aux_data.py` | Average flop NN over all 22,100 possible flops (bucketed directly) | Flop NN | — |
| 6 | `train_aux_network.py` | Train on preflop solutions | — | Auxiliary NN (169 buckets) |

### Hand Abstraction (Bucketing)

With 1,326 possible two-card hands, working at full resolution is expensive. DeepStack clusters similar hands into **buckets** using K-means with Earth Mover's Distance.

For the turn and flop networks the clustering is **global**: a single fixed set of 1,000 centroids is fit *once* over `(board, hand)` equity-distribution features and persisted in `data/buckets/`. Every board then assigns its hands to the **nearest global centroid**. This is essential — the value network has **no board input**, so bucket index `b` must mean the same strategic cluster on every board. (A per-board clustering that labels clusters in arbitrary k-means order would make the same index mean unrelated hands on different boards, i.e. an ill-posed training target; this was a real bug that is now fixed.)

- **Turn/Flop (1,000 global buckets):** Fit once via `scripts/fit_buckets.py`; assigned per board by nearest centroid. Feature = CDF histogram of a hand's showdown-equity distribution over future cards.
- **River (1,000 buckets):** Per-board 1D K-means on equity. River bucketing is only an in-solve abstraction (there is no river NN), so cross-board label consistency is not required here.
- **Preflop (169 types):** Strategically distinct hand types — 13 pocket pairs (AA…22), 78 suited combos, 78 offsuit combos.

Board-card order and hole-card order are **canonicalized**: `card_tools.canonicalize_board` sorts the board cards, and hands are stored as unordered `c1<c2` pairs (1,326 = C(52,2)). So `[Td Kd 2s 6c]` and `[6c Td Kd 2s]` — and `[Js 9c]` vs `[9c Js]` — are always treated as one and the same situation.

---

## Native C Extension

### Why C?

Turn data generation is the slowest step in the pipeline. Each turn sample requires solving a game tree with up to 70,000+ nodes across 1,000 CFR iterations. Profiling revealed:

- **42% of time:** Python interpreter overhead (for-loops over nodes, attribute access, PyTorch dispatch for tiny tensors)
- **19% of time:** Actual tensor computation (matrix multiplies for terminal equity)
- **<1% of time:** Tree setup (building the tree, initializing tensors)

The C extension (`cfr_native/`) replaces the inner CFR loop with native C code, eliminating the Python overhead. The tree structure is "flattened" into contiguous C arrays, the entire 1,000-iteration CFR solve runs in C, and results are copied back to Python.

**Speedup: ~2.4x** on Apple M4 Max (44s → 15s effective per sample with 8 workers).

### How It Works

1. Python builds the game tree and initializes terminal equity matrices as usual
2. `cfr_bridge.py` flattens the tree into C-compatible arrays (`FlattenedTree`)
3. The C function `cfr_solve()` runs all 1,000 CFR iterations natively:
   - Forward pass: regret matching + range propagation
   - Terminal evaluation: batched matrix multiply via BLAS (Accelerate on macOS, OpenBLAS on Linux)
   - Backward pass: CFV propagation + regret update (CFR+)
   - Average accumulation
4. Results (avg_cfvs, avg_strategy) are copied back to the Python tree

The C extension is **optional** — if not compiled, everything falls back to Python automatically.

### Building

**macOS (Apple Silicon):**
```bash
cd cfr_native
gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -ffp-contract=off \
    -framework Accelerate -o libcfr.dylib cfr_solver.c
```

**Linux (with OpenBLAS):**
```bash
sudo apt-get install libopenblas-dev
cd cfr_native
gcc -O2 -shared -fPIC -ffp-contract=off \
    -Wl,--no-as-needed -lopenblas -o libcfr.so cfr_solver.c
```

**Note for Linux:** The bridge (`cfr_bridge.py`) looks for `libcfr.dylib` by default (macOS). On Linux, change the extension to `.so` in `cfr_bridge.py`:
```python
_LIB_PATH = os.path.join(os.path.dirname(__file__), 'libcfr.so')
```

### Validation

The C extension produces slightly different results from Python due to different BLAS implementations (Accelerate/OpenBLAS vs PyTorch's Eigen). The first CFR iteration matches exactly (bit-identical), but small float32 accumulation differences compound over 1,000 iterations.

Typical divergence:
- **CFV difference:** 1-5% of pot (mean), up to ~30% in worst-case edge cases (very small pots with huge trees)
- **Strategy difference:** 0.1-0.4% mean, up to ~15% on individual hands
- **47/50 test fixtures pass** with tolerances atol_cfvs=50, atol_strategy=0.2

This level of divergence is acceptable for training data — the neural network learns from averages over thousands of samples, where individual noise washes out.

To run validation:
```bash
# Generate golden fixtures (one-time, takes hours):
python tests/generate_cfr_fixtures.py --count 50 --workers 8

# Validate C extension against golden fixtures:
python tests/test_cfr_native.py --backend native

# Validate Python against itself (should be 100% pass):
python tests/test_cfr_native.py --backend python
```

---

## Getting Started

### Installation

```bash
cd deepstack_nlhe
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Dependencies:** `torch>=2.0.0`, `numpy>=1.24.0`, `treys>=0.1.8`, `scikit-learn>=1.3.0`, `tqdm>=4.65.0`

**Optional — build C extension** (recommended, ~2.4x faster data generation):
```bash
cd cfr_native
gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -ffp-contract=off \
    -framework Accelerate -o libcfr.dylib cfr_solver.c
cd ..
```

**Device selection:** Auto-detects CUDA > MPS > CPU. Override with:
```bash
export DEEPSTACK_DEVICE=cpu   # or cuda, mps
```

### Quick Start: Full Training Pipeline

```bash
# Run the entire 6-step pipeline (small scale for testing):
bash scripts/train_all.sh --small

# Or full scale (days of computation):
bash scripts/train_all.sh --workers 8
```

> **Note:** `train_all.sh` predates the raw → bucketize split. Until it is
> updated, follow the step-by-step below, which includes the one-time
> `fit_buckets.py` and the per-street `bucketize_samples.py` steps.

---

## Data Generation

Training data is self-generated: random poker situations are solved by CFR, and the solutions become training targets for the neural networks. No external poker hand databases are needed.

Turn/flop generation writes **RAW, bucketing-agnostic** batches — `{street}_train_NNNN.raw.pt`, a dict of card-level tensors `{board, p1_range, p2_range, p1_cfv, p2_cfv, pot}`. The expensive CFR solve is the source of truth; bucketization is a separate, cheap, repeatable step (`scripts/bucketize_samples.py`). Change the bucketing (re-fit centroids, re-run bucketize) without ever re-solving.

After bucketizing, each training sample is:
- **Input** `(2*BC + 1)`: P1 bucket range + P2 bucket range + normalized pot
- **Target** `(2*BC)`: P1 bucket CFVs + P2 bucket CFVs (normalized by pot)
- **Mask** `(2*BC)`: Valid bucket indicators (some buckets are impossible due to card blocking)

Prerequisite (one-time): `python scripts/fit_buckets.py --street turn` (and `--street flop`) fits and persists the global centroids. For production quality, use more boards, e.g. `--n-boards 250 --max-fit-points 150000` (flop featurization is ~20× costlier per board than turn, so it takes longer).

### Step 1: Turn Data

Turn data is the most expensive to generate. Each sample solves a full turn-through-river tree exactly (no NN), with up to 70,000 nodes and 1,000 CFR iterations.

```bash
# Recommended on Apple M4 Max (6 workers is the measured sweet spot — see below):
python scripts/generate_turn_data.py --count 10000 --workers 6 --save-interval 50

# Full scale (paper uses 10M; ~500K-1M is plenty for a first, playable network):
python scripts/generate_turn_data.py --count 1000000 --workers 6 --save-interval 50

# Then bucketize the raw samples into trainable tensors (needs turn centroids):
python scripts/bucketize_samples.py --street turn
```

**Per-board generation.** `--board` pins generation to one exact board (all
samples go to train, no valid split). Pots can be stratified so the per-board
samples evenly cover the pot range:

```bash
# 60 samples on one turn, pots evenly tiling [1, 20000] (one random pot per ~333 step):
python scripts/generate_turn_data.py --board KdJsQsAc --count 60 \
    --pot-mode stratified --min-pot 1 --max-pot 20000 --workers 6 --use-native
```

**Sweep all canonical turns as a per-board queue (recommended).** There are
16,432 suit-isomorphic turn boards; `gen_turns_queue.py` processes them one
board at a time, in parallel across `--workers` boards. Each board → 60 samples
(12 per paper pot interval) → **one file** `data/train_samples/turn_train_<board>.raw.pt`.
"Done" = that file exists; it is written atomically and only after a successful
solve, so an interrupted run never loses or half-writes a board (at worst it is
re-solved and overwritten). The master list (`data/turn_work/canonical_turns.txt`)
is never mutated; done boards are skipped. End state: 16,432 files (~1M samples).

```bash
python scripts/gen_turns_queue.py --workers 6 --max-boards 200  # do 200 boards, then stop
python scripts/gen_turns_queue.py --workers 6                   # until none left
python scripts/gen_turns_queue.py --status                      # progress (counts files)
# independent machines without shared storage: give each a disjoint slice
python scripts/gen_turns_queue.py --workers 6 --shard 0/4       # machine 0 of 4
```

No validation split is produced here (generate it separately before training).
Pot sampling is the paper's 5 intervals with `--samples-per-interval` (default
12) **distinct** integer pots drawn per interval (no duplicate pot within a board)
— so per-board samples = `samples_per_interval × 5`:

| `--samples-per-interval` | samples/board | total (×16,432) |
|---|---|---|
| 12 (default) | 60 | ~986k |
| 10 | 50 | ~822k |
| 5 | 25 | ~411k |

**Recommended turn workflow (in order):**

```bash
cd deepstack_nlhe && source venv/bin/activate

# 0) one-time: remove any old (pre-global-bucketing) data so it isn't loaded later
rm -f data/train_samples/turn_train_* data/train_samples/turn_valid_*

# 1) one-time: fit the global bucket centroids (needed only by step 3; do anytime before it)
python scripts/fit_buckets.py --street turn --n-boards 200 --max-fit-points 150000 --force

# 2) generate raw data, one file per canonical board (resumable; run repeatedly / on many machines)
python scripts/gen_turns_queue.py --workers 6            # add --max-boards N for chunks, --shard i/N per machine
python scripts/gen_turns_queue.py --status              # progress

# 3) bucketize raw -> trainable tensors (cheap, repeatable; needs step 1)
python scripts/bucketize_samples.py --street turn

# 4) validation: generate separately right before training (ask if unsure)
# 5) train
python scripts/train_turn_network.py --epochs 350
```

Generation (step 2) does **not** need the centroids — it writes board-agnostic
raw card-level data; only bucketize (step 3) uses them. So you can re-fit
centroids and re-run step 3 without ever re-solving.

**Adding more samples later (`--append`).** The queue's default "done" check
is "any file exists for this board" — so a second run would skip already-done
boards. To *add* more samples to boards you've already generated **without
losing existing data**, use `--append`: each board's next run writes a
**next-pass file** (`turn_train_<board>_1.raw.pt`, then `_2.raw.pt`, ...), and
existing pass files are untouched. `bucketize_samples.py` and `train.py`
already glob all `*.raw.pt`/`*.inputs.pt`, so multiple passes per board are
automatically merged at training time. Example:

```bash
# first run: 25 samples/board (samples_per_interval=5)
python scripts/gen_turns_queue.py --workers 6 --samples-per-interval 5
# later: add another 25 samples to every board (no data lost)
python scripts/gen_turns_queue.py --workers 6 --samples-per-interval 5 --append
```

The default samples the **full paper pot distribution** (5 intervals from
[100,200) to [6000,19950]). Keep it that way for a correct model — see the
note on `--min-pot` below.

`--use-native` is **on by default** (pass `--no-use-native` to force the Python
solver). The native C solver is auto-built per platform — see the build note
in Setup. On machines where OpenBLAS is slow (some AMD/QEMU CPUs), rebuild the
C library with the manual-BLAS path (`-DUSE_MANUAL_BLAS`), which is often 2x
faster — see "Hardware benchmarks" below.

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--count N` | 100,000 | Number of training samples |
| `--workers N` | 0 (auto) | Parallel CPU workers. 0 = cpu_count - 2 |
| `--use-native` | **on** | C extension for CFR (`--no-use-native` to disable) |
| `--save-interval N` | 50 | Save every N samples (prevents data loss on interruption) |
| `--min-pot N` | 0 | Skip pots below N. ⚠️ **Speed hack, NOT for production data.** `--min-pot 400` drops the bottom 2 of 5 pot intervals (~40% of the distribution) — the network then never sees small-pot turns (limped/checked lines) and gives garbage CFVs there. Only use for a quick throughput test or prototype |
| `--max-pot N` | 0 | Skip pots above N (same caveat — hurts coverage) |
| `--device` | auto | `cpu`, `mps`, `cuda`, or `auto` |
| `--board-sampling` | random | `random` or `stratified` (cycle through all boards) |
| `--regenerate-valid` | off | Force re-generation of validation data |
| `--verbose` | off | Show per-sample timing |

### Hardware benchmarks & optimal settings

Turn-data throughput is **compute-bound and sensitive to per-core clock**, not
to core count alone. Measured (turn samples, native solver):

| Machine | Optimal workers | Throughput | Notes |
|---------|-----------------|-----------|-------|
| Apple M4 Max (12P+4E core) | **5-6** | ~575/hr (XS pots) | Laptop! Throughput *peaks at 5-6 and drops past it* — sustained all-core boost throttles. 12 workers ≈ 400/hr (worse than 6) |
| AMD EPYC 9374F (64-core, 3.85 GHz, bare metal) | **64** | ~430/hr | 128 SMT threads were *worse* (~180/hr) — compute-bound |
| QEMU virtual CPU (16 vCPU) | 8 | ~99/hr | Memory-bandwidth starved; avoid virtualized CPUs |

(M4 Max number is from a uniform XS-pot sweep; on the full mixed distribution
each sample is heavier so the optimum may nudge to 6-8, but the rule holds:
**don't max out laptop cores** — past the sweet spot, thermal throttling makes
more workers *slower*. Bare-metal desktop/server CPUs don't throttle like this,
so there you match workers to physical cores.)

Findings that matter when picking a worker count / machine:

- **Match workers to *physical* cores on bare metal; stay below that on a
  laptop.** SMT/hyperthreads hurt this workload, and laptop thermals make
  full-core load counterproductive.
- **`VECLIB_MAXIMUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1`** must be set so each
  worker's BLAS stays single-threaded; otherwise N workers oversubscribe and
  run ~2x slower. The `scripts/generate_*.py` entrypoints set these
  automatically before importing torch/numpy.
- **Manual-BLAS C build** beats OpenBLAS on the AMD EPYC parts tested
  (63s vs 162s per XS sample). On Linux: `cd cfr_native && gcc -O3 -march=native
  -ffast-math -funroll-loops -shared -fPIC -DUSE_MANUAL_BLAS -o libcfr.so cfr_solver.c`
- **Per-core clock dominates.** A 96-core 2.4 GHz part ≈ a 64-core 3.85 GHz part
  for this code (throughput ≈ cores × clock), so prefer high-clock CPUs and
  judge cloud servers on **price-per-sample**, not core count.

### Step 2: Train Turn Network

```bash
python scripts/train_turn_network.py --epochs 350
```

Trains a 7x500 PReLU network on the generated turn data. Uses Adam optimizer with learning rate 0.001, dropping to 0.0001 at epoch 200.

**Output:** `data/models/turn_value_net.pt`

### Step 3: Flop Data

Requires a trained turn network. Each sample solves a flop tree with depth limit at the flop-turn boundary, using the turn NN to estimate values.

```bash
python scripts/generate_flop_data.py --count 50000 --workers 8

# Then bucketize (needs flop centroids; turn centroids must already exist,
# since flop generation queries the turn NN at the turn boundary):
python scripts/bucketize_samples.py --street flop
```

**Note:** `--batch-board-size 20` (default) generates 20 samples per board, amortizing the board setup cost.

**GPU path (much faster):** `batched_flop_gen.py` solves N range-pairs per
(board, pot) in one vectorized pass, depth-limited at the flop→turn boundary.
Measured 2026-07-08 on an RTX 5090: **~40,000 samples/h** at `--batch 128
--spi 2` (rate is flat across batch 64–256 — GPU-saturated; 128 maximizes
board diversity). Two boxes generate 1M flop samples in ~12.5 h. Each box
needs a one-time `scripts/build_rank_table.py --workers 30` and
`python3.12-dev` (see SERVER_STATUS.md "Flop-gen GPU speed test" for the
measurements, per-board setup breakdown, and launch commands).

### Step 4: Train Flop Network

```bash
python scripts/train_flop_network.py --epochs 350
```

**Output:** `data/models/flop_value_net.pt`

### Step 5: Auxiliary (Preflop) Data

Requires a trained flop network. Unlike turn/flop, auxiliary data is generated by directly averaging the flop NN over all 22,100 possible flops — no CFR solving needed.

```bash
python scripts/generate_aux_data.py --count 1000000
```

### Step 6: Train Auxiliary Network

```bash
python scripts/train_aux_network.py --epochs 350
```

**Output:** `data/models/preflop_value_net.pt`

### Incremental Data Generation

Raw data accumulates across runs. Each call creates a new numbered raw batch file:

```bash
python scripts/generate_turn_data.py --count 100   # → turn_train_0001.raw.pt (100 samples)
python scripts/generate_turn_data.py --count 100   # → turn_train_0002.raw.pt (+100 samples)
python scripts/bucketize_samples.py --street turn  # bucketizes all raw batches (skips done ones)
# Training script loads all bucketized batches = 200 samples total
```

Validation data is generated once on the first run and reused. Use `--regenerate-valid` to force re-generation.

### Progressive Save

With `--save-interval 50`, data is saved every 50 samples instead of at the end. If a multi-day generation run is interrupted, you lose at most 50 samples instead of everything.

```bash
# Saves a batch every 50 samples:
python scripts/generate_turn_data.py --count 10000 --save-interval 50 --workers 8 --use-native
```

---

## Playing

All play modes require trained neural networks (`data/models/turn_value_net.pt`, `flop_value_net.pt`, `preflop_value_net.pt`).

### Interactive Mode

```bash
python deepstack.py
```

### Human vs Bot

```bash
python game_manager.py --mode human --hands 10
```

### Bot vs Bot

```bash
python game_manager.py --mode selfplay --hands 100
```

### ACPC Protocol

Connect to an [ACPC](http://www.computerpokercompetition.org/) dealer server:

```bash
python acpc_client.py --server localhost --port 48777
```

### Python API

```python
from deepstack import DeepStackPlayer

player = DeepStackPlayer()  # loads trained models
player.start_new_hand(position=1, hand=['Ah', 'Kd'])
action = player.act(board=[], bets=[50, 100], street=0, current_player=1)
# action = {'action': 'raise', 'raise_amount': 200}
```

---

## Benchmarking

A deterministic benchmark script compares performance across machines and code changes using 5 fixed test cases of varying tree sizes:

```bash
# Benchmark Python CFR:
python scripts/benchmark_fixed.py

# Benchmark native C extension:
python scripts/benchmark_fixed.py --native

# Skip the largest case (saves time):
python scripts/benchmark_fixed.py --native --skip-xl
```

**Requires fixture files** in `tests/fixtures/`. Generate them with:
```bash
python tests/generate_cfr_fixtures.py --count 50 --workers 8
```

**Results on Apple M4 Max (16 cores, 48GB):**

| Case | Nodes | Python | Native C | Speedup |
|------|-------|--------|----------|---------|
| XS (pot=19058) | 441 | 48s | 15s | 3.2x |
| S (pot=5976) | 2,907 | 82s | 34s | 2.4x |
| M (pot=1359) | 13,725 | 220s | 90s | 2.4x |
| L (pot=806) | 22,227 | 320s | 123s | 2.6x |
| XL (pot=293) | 46,005 | 680s | 280s | 2.4x |

**Data generation throughput (12 workers, native C, M4 Max):**
- **~15s per sample effective**
- **100,000 samples ≈ 18 days**

---

## Hardware Requirements

Turn data generation is the most resource-intensive step. Each worker runs a CFR solver that builds and traverses game trees with up to 70,000 nodes.

### Memory per worker

Each worker needs **0.7 GB base + up to 5 GB for large trees**:

```
Per tree node (~75 KB):
  ranges:      2 × 1326 × 4 bytes =  10.6 KB
  cfvs:        2 × 1326 × 4 bytes =  10.6 KB
  avg_cfvs:    2 × 1326 × 4 bytes =  10.6 KB
  regrets:    ~4 × 1326 × 4 bytes =  21.2 KB
  strategy:   ~4 × 1326 × 4 bytes =  21.2 KB

Worst case: pot=130 → 69,000 nodes × 75 KB ≈ 5 GB per worker
Average:    ~1.5-2 GB per worker
Base:       PyTorch CPU-only runtime ≈ 0.5 GB
```

**Formula: `RAM needed ≈ workers × 2 GB (average) + 20% headroom`**

### Sizing guide

| Workers | RAM needed | Throughput (EPYC 7702) | Throughput (M4 Max native) |
|---------|-----------|------------------------|----------------------------|
| 8 | 20 GB | ~17s/sample | ~18s/sample |
| 12 | 30 GB | ~11s/sample | ~15s/sample |
| 32 | 80 GB | ~4s/sample | — |
| 48 | 120 GB | ~3s/sample | — |
| 96 | 250 GB | ~1.5s/sample | — |

### Important notes

- **Use CPU-only PyTorch on servers** (`pip install torch --index-url https://download.pytorch.org/whl/cpu`). The CUDA version adds ~2.5 GB per worker for unused GPU libraries.
- **Do not use swap/page file.** CFR iterates over the entire tree 1,000 times with random access. Swapped memory causes catastrophic slowdown (10-100x).
- **Set CPU governor to performance** on Linux: `echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`
- **Native C extension** gives ~2.4x speedup on macOS (Apple Accelerate). On Linux, benefit depends on BLAS library — if PyTorch uses MKL internally, the C extension with OpenBLAS may be slower. Test with `python scripts/benchmark_fixed.py --native` vs without `--native`.

---

## Project Structure

```
deepstack_nlhe/
├── settings.py              — All game/CFR/NN parameters (single source of truth)
├── card_tools.py            — Card representation (52 cards, 1326 hands), vectorized ops
├── evaluator.py             — Hand strength evaluation (wraps treys library)
├── terminal_equity.py       — Payoff matrices at terminal nodes (1326x1326)
├── bet_sizing.py            — Dynamic bet sizes per street/action count (Paper Table S3)
├── tree_builder.py          — Sparse lookahead tree construction
├── lookahead.py             — CFR+ solver (iterative, batched terminal equity, LRU caches)
├── cfrd_gadget.py           — CFR-D gadget for opponent range recovery (blend b=0.9)
├── resolving.py             — Re-solving API (auto depth-limit when NN provided)
├── bucketer.py              — K-means clustering with EMD for hand abstraction
├── bucket_conversion.py     — Range <-> bucket range conversion
├── net_builder.py           — NN architecture (7x500 PReLU, zero-sum output, no BatchNorm)
├── value_nn.py              — Trained model inference wrapper
├── next_round_value.py      — NN-based CFV estimation at street boundaries
├── auxiliary_value.py       — Preflop CFV via 169 hand types (drop-in for NextRoundValue)
├── range_generator.py       — Random range generation via recursive binary splitting
├── data_generation.py       — Training data generation (parallel, progressive save)
├── train.py                 — NN training loop (Adam + MaskedHuberLoss)
├── continual_resolving.py   — Game state tracking, decision management during play
├── deepstack.py             — Main player class + interactive mode
├── game_manager.py          — Local game engine (human vs bot, bot vs bot)
├── acpc_client.py           — ACPC protocol TCP client
├── requirements.txt         — Python dependencies
│
├── cfr_native/              — C extension for fast CFR solving
│   ├── cfr_solver.h         — C API (FlatTree, TerminalGroup, cfr_solve)
│   ├── cfr_solver.c         — Implementation (~500 lines, BLAS matmul)
│   ├── cfr_bridge.py        — Python<->C bridge via ctypes
│   └── libcfr.dylib/.so     — Compiled shared library
│
├── scripts/
│   ├── generate_turn_data.py    — Step 1: turn data (exact river solving)
│   ├── train_turn_network.py    — Step 2: train turn NN
│   ├── generate_flop_data.py    — Step 3: flop data (uses turn NN)
│   ├── train_flop_network.py    — Step 4: train flop NN
│   ├── generate_aux_data.py     — Step 5: auxiliary data (uses flop NN)
│   ├── train_aux_network.py     — Step 6: train auxiliary NN
│   ├── train_all.sh             — Full 6-step pipeline
│   └── benchmark_fixed.py       — Deterministic performance benchmark
│
├── tests/
│   ├── generate_cfr_fixtures.py — Generate golden test fixtures
│   ├── test_cfr_native.py       — Validate C extension against fixtures
│   └── fixtures/                — Saved test cases (.pt files)
│
└── data/                        — Generated at runtime
    ├── models/                  — Trained NN checkpoints
    ├── train_samples/           — Training data batches
    └── buckets/                 — Bucket mapping files
```

---

## Configuration

All parameters are centralized in `settings.py`:

**Game:**
- `small_blind = 50`, `big_blind = 100`, `stack = 20,000`

**CFR (from Paper Table S3):**
- Turn/Flop/Preflop: 1,000 iterations (skip first 500/500/980)
- River: 2,000 iterations (skip first 1,000)
- Bet sizing: dynamic per street and action count

**Neural Network:**
- 7 hidden layers x 500 units, PReLU, zero-sum output
- Training: Adam, lr=0.001 → 0.0001 at epoch 200, batch_size=1000, 350 epochs

**Data Scale (development defaults / paper values):**
- Turn: 100K / 10M samples
- Flop: 50K / 1M samples
- Auxiliary: 1M / 10M samples

---

## References

- Moravcik et al., "DeepStack: Expert-Level Artificial Intelligence in Heads-Up No-Limit Poker," *Science*, 2017. [DOI:10.1126/science.aam6960](https://www.science.org/doi/10.1126/science.aam6960)
- Moravcik et al., DeepStack Supplementary Materials (Table S3: bet sizing, CFR parameters, network architecture)
- Zinkevich et al., "Regret Minimization in Games with Incomplete Information," *NeurIPS*, 2007. (Original CFR algorithm)
- Tammelin, "Solving Large Imperfect Information Games Using CFR+," 2014. (CFR+ variant used in this implementation)
