# DeepStack NLHE — Progress Tracker

## Goal
Implement DeepStack algorithm for No-Limit Texas Hold'em in Python,
based on the DeepStack paper and the Leduc Hold'em reference implementation.

## Architecture Overview
DeepStack uses continual re-solving with depth-limited lookahead and
neural networks to approximate counterfactual values at street boundaries.

Training order (bottom-up):
1. Turn network — solve turn situations exactly through the river (no NN)
2. Flop network — depth-limited solving using trained turn network
3. Auxiliary (preflop) network — solved using flop network, 169 hand types

From the paper:
> "For the turn round, we did not use a neural network after the final
> river card, but instead solved to the end of the game."

> "We also train an auxiliary network that takes inputs and provides
> outputs in a 169 bucket preflop representation."

During play:
- Turn/River: solve directly (tree extends through river, exact terminal equity)
- Flop: depth-limited lookahead, turn NN at flop→turn boundary
- Pre-flop: auxiliary network in omitted CFR iterations, exact flop-network enumeration in the final averaged iterations

## Project Structure
```
deepstack_nlhe/
├── PROGRESS.md              ← this file
├── requirements.txt         ← dependencies
├── settings.py              ← game params, CFR params, NN params
├── card_tools.py            ← card manipulation, hand enumeration
├── evaluator.py             ← hand strength evaluation (wraps treys)
├── terminal_equity.py       ← payoff matrices at terminal nodes
├── bet_sizing.py            ← allowed bet sizes (pot fractions + all-in)
├── tree_builder.py          ← sparse lookahead tree construction
├── lookahead.py             ← CFR on game tree (iterative, multi-board TE)
├── cfrd_gadget.py           ← CFR-D gadget for opponent range recovery
├── resolving.py             ← re-solving API (auto limit_to_street)
├── bucketer.py              ← hand clustering (K-means with EMD)
├── bucket_conversion.py     ← range ↔ bucket range conversion
├── net_builder.py           ← NN architecture (7 layers, PReLU, zero-sum)
├── value_nn.py              ← trained model inference wrapper
├── next_round_value.py      ← NN-based CFV estimation at street boundary
├── auxiliary_value.py        ← preflop CFV estimation (169 hand types)
├── range_generator.py       ← random range generation for training
├── data_generation.py       ← training data generation via resolving
├── train.py                 ← NN training loop (Adam + Huber loss)
├── continual_resolving.py   ← continual re-solving during play
├── deepstack.py             ← main player class
├── game_manager.py          ← local game engine: human vs bot, bot vs bot
├── acpc_client.py           ← ACPC protocol TCP client for external servers
└── scripts/
    ├── generate_buckets.py
    ├── generate_turn_data.py    ← Step 1: turn data (solves through river)
    ├── train_turn_network.py    ← Step 2: train turn NN
    ├── generate_flop_data.py    ← Step 3: flop data (uses turn NN)
    ├── train_flop_network.py    ← Step 4: train flop NN
    ├── generate_aux_data.py     ← Step 5: aux data (uses flop NN, 169 buckets)
    ├── train_aux_network.py     ← Step 6: train auxiliary NN
    ├── train_all.sh             ← full 6-step pipeline
    └── play.py
```

## How to Run

```bash
cd deepstack_nlhe
source venv/bin/activate
# Run tests:
python -c "import card_tools; print('card_tools OK')"
```

## Current Status

### Phase 1: Foundation [COMPLETED]
- [x] settings.py — game parameters, CFR params, NN params
- [x] card_tools.py — 52 cards, 1326 hands, board generation, card blocking
      Vectorized `get_possible_hand_indexes` using PyTorch tensor ops.
- [x] evaluator.py — 5-card poker hand evaluation via treys
- [x] terminal_equity.py — payoff matrix computation (1326×1326)
      Fixed critical call matrix sign error (swapped add/sub).

### Phase 2: Tree & CFR [COMPLETED]
- [x] bet_sizing.py — allowed bet sizes (pot fractions + all-in)
- [x] tree_builder.py — sparse lookahead tree construction
      Dynamic bet sizing per node based on street and action count (Paper Table S3).
- [x] lookahead.py — CFR on game tree (iterative, multi-board terminal equity)
      Fixed unscaled NN values at depth-limited nodes (added pot_size multiplication).
      Fixed double accumulation of avg_cfvs (root + children only).
      Per-board TerminalEquity for multi-street trees (turn→river).
- [x] cfrd_gadget.py — CFR-D gadget with opponent range blend (b=0.9)
- [x] resolving.py — re-solving API
      Auto `limit_to_street`: True when NN provided, False otherwise.
      Turn solving extends through river to end of game (no NN needed).

### Phase 3: Neural Network & Bucketing [COMPLETED]
- [x] bucketer.py — K-means clustering with Earth Mover's Distance
      River: 1D K-means on normalized hand ranks.
      Turn/Flop: K-means on CDF histograms of hand-strength distributions.
      Preflop: 169 strategically distinct hand types (pairs/suited/offsuit).
- [x] bucket_conversion.py — range ↔ bucket range conversion
      Supports custom bucket_count (169 for auxiliary, 1000 for post-flop).
- [x] net_builder.py — NN architecture (7×500 hidden, PReLU, zero-sum)
      No BatchNorm (matches paper and Lua reference).
      Accepts variable bucket_count for auxiliary network (169).
- [x] value_nn.py — trained model loading and inference
      Supports custom bucket_count for auxiliary network.
- [x] next_round_value.py — NN-based CFV estimation at street boundary
- [x] auxiliary_value.py — preflop CFV estimation via 169 hand types
      Drop-in replacement for NextRoundValue at preflop→flop boundary.
      Single NN forward pass instead of enumerating 22,100 flops.

### Phase 4: Data Generation & Training [COMPLETED]
- [x] range_generator.py — random range generation via recursive binary splitting
- [x] data_generation.py — training data via resolving
      Custom pot sampling distribution (5 intervals, paper Supplement).
      Correct pot feature normalization (min(bets)/stack).
      Supports custom bucket_count for auxiliary data (169).
      Parallel generation with --workers N.
      Accumulating batch files across runs.
- [x] train.py — training loop (Adam + MaskedHuberLoss)
      LR schedule: 0.001 → 0.0001 after 200 epochs (gamma=0.1).
      Supports custom bucket_count for auxiliary network.

### Phase 5: Player [COMPLETED]
- [x] continual_resolving.py — continual re-solving during play
      Uses auxiliary NN only in omitted preflop CFR iterations, then exact flop NN enumeration for the averaged iterations.
      Falls back to exact flop NN enumeration if auxiliary not available.
      Turn/River: no depth limit (solves to end of game).
- [x] deepstack.py — main player class + interactive mode
- [x] game_manager.py — human vs bot, bot vs bot
- [x] acpc_client.py — ACPC protocol TCP client

## Training Pipeline

### Overview

| Step | Script | Tree approach | Uses NN | Trains |
|------|--------|---------------|---------|--------|
| 1 | generate_turn_data.py | Solve through river (exact) | None | — |
| 2 | train_turn_network.py | — | — | Turn NN (1000 buckets) |
| 3 | generate_flop_data.py | Depth-limited to flop | Turn NN | — |
| 4 | train_flop_network.py | — | — | Flop NN (1000 buckets) |
| 5 | generate_aux_data.py | Depth-limited to preflop | Flop NN | — |
| 6 | train_aux_network.py | — | — | Auxiliary NN (169 buckets) |

### Commands

```bash
cd deepstack_nlhe
source venv/bin/activate

# === Full pipeline ===
bash scripts/train_all.sh

# === Step by step ===

# Step 1: Turn data (solves through river — slow but exact, no NN needed)
python scripts/generate_turn_data.py --count 100000

# Step 2: Train turn NN
python scripts/train_turn_network.py --epochs 350

# Step 3: Flop data (uses turn NN at flop→turn boundary)
python scripts/generate_flop_data.py --count 50000

# Step 4: Train flop NN
python scripts/train_flop_network.py --epochs 350

# Step 5: Auxiliary (preflop) data (uses flop NN, 169 hand types)
python scripts/generate_aux_data.py --count 1000000

# Step 6: Train auxiliary NN
python scripts/train_aux_network.py --epochs 350
```

### Incremental data generation

Training data accumulates across runs. Each call creates a new batch file:
```bash
python scripts/generate_turn_data.py --count 100   # → turn_train_0001 (100 samples)
python scripts/generate_turn_data.py --count 100   # → turn_train_0002 (+100 samples)
# train.py will load all batches = 200 samples total
```

Validation data is generated once on the first run and reused.
To force re-generation: `--regenerate-valid`.

### Parallel generation (multi-core)

```bash
# Auto-detect workers (cpu_count - 2):
python scripts/generate_turn_data.py --count 10000 --workers 0

# Explicit worker count:
python scripts/generate_turn_data.py --count 10000 --workers 15
```

## How to Play

```python
from deepstack import DeepStackPlayer

player = DeepStackPlayer()  # loads trained models
player.start_new_hand(position=1, hand=['Ah', 'Kd'])
action = player.act(board=[], bets=[50, 100], street=0, current_player=1)
# action = {'action': 'raise', 'raise_amount': 200}
```

Or interactive mode:
```bash
python deepstack.py
```

### Human vs Bot
```bash
python game_manager.py --mode human --hands 10
```

### Bot vs Bot (self-play)
```bash
python game_manager.py --mode selfplay --hands 100
```

### ACPC server
```bash
python acpc_client.py --server localhost --port 48777
```

## Bug Fixes & Paper Alignment (Audit)

Comprehensive audit comparing the Python implementation against the
DeepStack paper, supplement, and Lua reference for Leduc Hold'em.

### Critical bugs fixed

1. **terminal_equity.py — call matrix sign error**
   `add_`/`sub_` were swapped in `_get_last_round_call_matrix`, producing
   negated CFVs. This inverted all regrets and broke CFR+.

2. **lookahead.py — unscaled NN values**
   Neural network outputs at depth-limited nodes were not multiplied by
   `pot_size`, leading to wildly incorrect CFVs at street boundaries.

3. **lookahead.py — double accumulation of avg_cfvs**
   Non-terminal children of the root were double-accumulated and
   double-normalized. Fixed to accumulate only root + immediate children.

4. **data_generation.py — pot feature 2x mismatch**
   Training used `pot/stack` while inference used `min(bets)/stack` where
   `min(bets) = pot/2`. Fixed by setting `node.bets = [pot, pot]`.

5. **train.py — learning rate schedule**
   StepLR gamma was ~0.98 (2% drop) instead of 0.1 (10x drop from
   0.001 to 0.0001 after 200 epochs as specified in the paper).

### Significant improvements

6. **net_builder.py — removed BatchNorm**
   Paper and Lua reference use only Linear + PReLU. BatchNorm was not
   mentioned and is not present in the reference implementation.

7. **tree_builder.py — dynamic bet sizing (Paper Table S3)**
   Bet sizing now varies by street and action count instead of being
   fixed for the entire tree.

8. **cfrd_gadget.py — opponent range blend (b=0.9)**
   The `opponent_range_blend` setting was defined but never used.
   Now reconstructed opponent range is blended with uniform.

9. **bucketer.py — K-means with EMD**
   Replaced simple percentile bucketing with K-means clustering using
   Earth Mover's Distance on hand-strength CDF histograms.

10. **data_generation.py — custom pot sampling**
    Replaced uniform pot sampling with the paper's 5-interval distribution.

### Architecture alignment

11. **No river NN** — Paper uses only turn + flop + auxiliary networks.
    Turn solving extends through river to end of game (exact solution).
    River scripts removed from pipeline.

12. **Auxiliary network (169 hand types)** — New preflop network using
    169 strategically distinct hand types instead of 1000 post-flop buckets.
    Replaces expensive 22,100-flop enumeration with single NN forward pass.

13. **Multi-board terminal equity** — Lookahead now creates per-board
    TerminalEquity objects for trees spanning multiple streets
    (e.g., turn tree extending through river).

### Performance optimizations

14. **card_tools.py — vectorized `get_possible_hand_indexes`**
    Replaced Python for-loop with PyTorch tensor operations.

15. **bucketer.py — vectorized bucketing**
    All bucketing functions use vectorized numpy/torch operations.

## Decisions Made
- Hand evaluator: treys library
- Bucketing: K-means with Earth Mover's Distance (paper specification)
- Preflop bucketing: 169 hand types (pairs/suited/offsuit)
- Project location: deepstack_nlhe/ directory alongside Source/
- Language: Python with PyTorch
- NN architecture: 7×500, PReLU, zero-sum (no BatchNorm)
- NN pot input: normalized by stack size (pot / 20000)
- Turn solving: no depth limit, plays through river (paper approach)
- Pot sampling: custom 5-interval distribution (paper supplement)
- LR schedule: 0.001 → 0.0001 at epoch 200 (StepLR gamma=0.1)
- Opponent range blend: b=0.9 (paper supplement)

## Notes
- Training data is self-generated (random situations solved by CFR)
- No external poker hand databases needed
- Training order: Turn → Flop → Auxiliary (bottom-up, no river NN)
- Turn tree solves through river (~48 river subtrees, exact but slower)
- Flop tree with turn NN: ~200 nodes (~1-2s/sample)
- Auxiliary data uses flop NN over 22,100 flops (slow, but only for training)
- CFV targets normalized by pot size for NN training
- Training log saved as CSV to data/models/{street}_training_log.csv
- Model checkpoints: best.pt, value_net.pt (final), epoch_N.pt (periodic)
- lookahead.py optimized: iterative CFR, pre-allocated buffers, in-place ops

