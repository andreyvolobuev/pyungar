# Abstraction & Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the bot's card abstraction measurable and improvable without ever re-solving the 2-month turn dataset, and fix three code defects found by the audit.

**Architecture:** The 2.1M preserved raw samples are card-level (`board, p1_range, p2_range, p1_cfv, p2_cfv, pot`) and therefore accept any bucketing scheme. A new offline bench measures, for a candidate scheme, the error a *perfect* network would still suffer — so schemes get ranked in minutes instead of GPU-days. A new streaming dataset bucketizes per mini-batch, removing the disk ceiling that makes k>1000 impossible today. A fixed strategy battery turns "did the bot get better?" into a diffable number.

**Tech Stack:** Python 3.11, PyTorch 2.10 (MPS on this laptop), numpy, pytest. No new dependencies.

## Global Constraints

- Working directory for every command is the repo root (`pyungar/`). `settings.py` resolves `data/` relatively; another CWD silently reads the wrong files.
- Run Python as `PYTHONPATH=. venv/bin/python ...`. The venv has no editable install.
- Import by full path (`from deepstack.solver import lookahead`). `deepstack/__init__.py` stays empty.
- Turn training data is **never** regenerated. Any change to bucketing is applied by re-projecting existing `*.raw.pt`.
- Pot normalization is `pot / 20000` and `pot = min(bets)` everywhere. Do not introduce a second convention.
- Bet sizes are integer chip amounts, not floats.
- Never mutate `settings.cfr_iters` / `settings.cfr_skip_iters` at module import without restoring them.
- Existing behaviour at `bucket_count = 1000` must stay bit-identical unless a task explicitly changes it.

## File Structure

**Create:**
- `deepstack/eval/__init__.py` — empty package marker.
- `deepstack/eval/abstraction.py` — the bucketing-floor metric. Pure function over one raw sample; no I/O, no CLI.
- `deepstack/eval/battery.py` — spot definitions + measurement of range-weighted action frequencies. No I/O.
- `deepstack/training/raw_dataset.py` — lazy raw-batch reader that bucketizes per mini-batch.
- `bench/abstraction_floor.py` — CLI driving `eval/abstraction.py` across candidate schemes.
- `scripts/inventory_raw.py` — read-only report over `data/train_samples/*.raw.pt`.
- `scripts/run_battery.py` — CLI driving `eval/battery.py`, writes/diffs a JSON baseline.
- `tests/test_warm_start_units.py`, `tests/test_player_node_state.py`, `tests/test_abstraction_floor.py`, `tests/test_raw_dataset.py`, `tests/test_battery.py`.

**Modify:**
- `deepstack/solver/lookahead.py` — add `_to_follow_through_units`, use it in `_compute` (lines 586-607).
- `deepstack/play/player.py:74-87` — extract `_build_node`, accept raise-legality state.
- `deepstack/play/game_manager.py:262-268, 186-188` — pass that state through.
- `tests/test_resolve_position.py`, `tests/test_chance_action_cfv.py` — restore settings on teardown.
- `deepstack/training/train.py` — optional streaming path.

Boundaries: every `deepstack/eval/*` module is pure computation and is unit-testable without models or data files; every `scripts/*` and `bench/*` file is a thin CLI over it. That split is what makes the metric testable at all.

---

### Task 1: Stop test modules leaking CFR settings

**Files:**
- Modify: `tests/test_resolve_position.py:31-32`
- Modify: `tests/test_chance_action_cfv.py:36-38`

**Interfaces:**
- Consumes: nothing.
- Produces: nothing importable. Guarantees `settings.cfr_iters == {0:1000, 1:1000, 2:1000, 3:2000}` after any test module finishes.

> **Correction (recorded after implementation).** Steps 2-3 below, as
> originally written, do not work — verified during review. Two problems:
> (a) both modules collected zero `test_*` items, and pytest never calls
> `setup_module` / `teardown_module` for a module that contributes no test,
> so the teardown never fired; (b) pytest imports every module during
> collection before running any test, so an import-time override is visible
> to every earlier-running test — which is why
> `test_cfr_iter_overrides::test_defaults_table_s3` failed while
> `test_table_s3_actions` passed.
>
> What actually landed (commits `6e76a89..82c5e20`): a `tests/conftest.py`
> plus a shared `tests/_cfr_settings_snapshot.py` capture the pristine
> defaults once, before any test module is imported; each module applies its
> lowered counts from `_apply_lowered_iters()`, called only from
> `setup_module` (pytest) and from the top of its `if __name__ ==
> '__main__':` block (direct run, which the modules' docstrings document);
> `teardown_module` restores from the pristine snapshot; a collected test in
> each module makes pytest fire the hooks. `conftest.py` needs its own
> `sys.path` bootstrap or bare `venv/bin/pytest tests/` aborts collection.
> Result: 254 passed, and the known-broken list drops from six to five.

- [ ] **Step 1: Reproduce the failure**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_resolve_position.py tests/test_table_s3_actions.py -q`
Expected: FAIL in `test_remaining_actions_and_iterations` with `{2: 50} != {2: 1000}`.

- [ ] **Step 2: Add snapshot + teardown to `tests/test_resolve_position.py`**

Replace lines 31-32:

```python
# Lowered for speed — this module only checks position bookkeeping, not
# convergence. pytest imports every test module into ONE process, so the
# override must be undone in teardown_module or it poisons every module
# collected afterwards (that is what broke test_table_s3_actions).
_SAVED_CFR_ITERS = dict(settings.cfr_iters)
_SAVED_CFR_SKIP_ITERS = dict(settings.cfr_skip_iters)

settings.cfr_iters[settings.TURN] = 50
settings.cfr_skip_iters[settings.TURN] = 25


def teardown_module(_module):
    settings.cfr_iters.clear()
    settings.cfr_iters.update(_SAVED_CFR_ITERS)
    settings.cfr_skip_iters.clear()
    settings.cfr_skip_iters.update(_SAVED_CFR_SKIP_ITERS)
```

- [ ] **Step 3: Add the same to `tests/test_chance_action_cfv.py`**

Replace lines 36-38:

```python
ITERS, SKIP = 100, 50

_SAVED_CFR_ITERS = dict(settings.cfr_iters)
_SAVED_CFR_SKIP_ITERS = dict(settings.cfr_skip_iters)

settings.cfr_iters[settings.TURN] = ITERS
settings.cfr_skip_iters[settings.TURN] = SKIP


def teardown_module(_module):
    settings.cfr_iters.clear()
    settings.cfr_iters.update(_SAVED_CFR_ITERS)
    settings.cfr_skip_iters.clear()
    settings.cfr_skip_iters.update(_SAVED_CFR_SKIP_ITERS)
```

- [ ] **Step 4: Verify the pair passes**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_resolve_position.py tests/test_table_s3_actions.py -q`
Expected: PASS.

- [ ] **Step 5: Verify the whole suite**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/ -q 2>&1 | tail -5`
Expected: `test_table_s3_actions` no longer appears in failures. Record the remaining failure count — `test_next_round_disk_cache` and `test_bucket_table` are known-broken and out of scope.

- [ ] **Step 6: Commit**

```bash
git add tests/test_resolve_position.py tests/test_chance_action_cfv.py
git commit -m "fix(tests): restore CFR iteration settings on module teardown"
```

---

### Task 2: Fix warm-start unit mismatch

The gadget's range is a per-hand follow-through **probability** (all-ones = "always follow", vector sums to the number of valid hands). The warm-start estimate arrives as a probability **distribution** (sums to 1). Blending them unscaled reduces the estimate to noise: measured max of the reconstructed opponent range is 0.101 instead of 1.0.

**Files:**
- Modify: `deepstack/solver/lookahead.py` (add module-level helper; edit `_compute` lines 586-607)
- Test: `tests/test_warm_start_units.py`

**Interfaces:**
- Consumes: `card_tools.get_possible_hand_indexes(board) -> (1326,) float mask`, `card_tools.get_uniform_range(board) -> (1326,) distribution`.
- Produces: `lookahead._to_follow_through_units(range_estimate: torch.Tensor, board: Optional[torch.Tensor]) -> torch.Tensor` — same shape, values in [0, 1], zero on blocked hands.

- [ ] **Step 1: Write the failing test**

Create `tests/test_warm_start_units.py`:

```python
"""The warm-start range must live on the gadget's scale, not the range's.

CFRDGadget.compute_opponent_range returns a per-hand follow-through
probability: "always follow" is 1.0 per valid hand. The estimate handed to
warm start is a distribution over hands (sums to 1, ~0.00085 per hand).
Blending them unscaled made the estimate contribute nothing.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.solver import lookahead


def test_uniform_estimate_maps_to_always_follow():
    board = card_tools.string_to_board('Kd8s3h')
    mask = card_tools.get_possible_hand_indexes(board)
    uniform = card_tools.get_uniform_range(board)

    scaled = lookahead._to_follow_through_units(uniform, board)

    assert torch.allclose(scaled, mask, atol=1e-4), (
        f'uniform estimate must become all-ones on valid hands, '
        f'got max={scaled.max().item()}')


def test_blocked_hands_stay_zero():
    board = card_tools.string_to_board('Kd8s3h')
    mask = card_tools.get_possible_hand_indexes(board)
    uniform = card_tools.get_uniform_range(board)

    scaled = lookahead._to_follow_through_units(uniform, board)

    assert scaled[mask == 0].abs().max().item() == 0.0


def test_concentrated_estimate_clamped_to_probability():
    board = card_tools.string_to_board('Kd8s3h')
    estimate = torch.zeros(card_tools.HAND_COUNT,
                           dtype=settings.dtype, device=settings.device)
    valid = torch.nonzero(
        card_tools.get_possible_hand_indexes(board)).flatten()
    estimate[valid[0]] = 1.0  # all mass on a single hand

    scaled = lookahead._to_follow_through_units(estimate, board)

    assert scaled.max().item() <= 1.0 + 1e-6
    assert scaled[valid[0]].item() > 0.99
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_warm_start_units.py -q`
Expected: FAIL with `AttributeError: module 'deepstack.solver.lookahead' has no attribute '_to_follow_through_units'`.

- [ ] **Step 3: Add the helper to `deepstack/solver/lookahead.py`**

Insert after the cache helpers (after `_bucket_te_cache_put`, around line 92):

```python
def _to_follow_through_units(range_estimate: torch.Tensor,
                             board: Optional[torch.Tensor]) -> torch.Tensor:
    """Rescale a range DISTRIBUTION onto the gadget's per-hand scale.

    CFRDGadget.compute_opponent_range returns a per-hand follow-through
    PROBABILITY, so "no information" is 1.0 for every valid hand and the
    vector sums to the number of valid hands. The warm-start estimate arrives
    normalized as a distribution (sums to 1). Multiplying by the valid-hand
    count puts a uniform estimate at exactly 1.0 per hand; without it the
    estimate is ~1/1176 of the gadget's scale and blending silently discards
    it (Supplement, "Opponent range warm-start").
    """
    mask = card_tools.get_possible_hand_indexes(board)
    n_valid = mask.sum().clamp(min=1.0)
    return (range_estimate * n_valid).clamp(min=0.0, max=1.0) * mask
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_warm_start_units.py -q`
Expected: 3 passed.

- [ ] **Step 5: Use the helper in `_compute`**

In `deepstack/solver/lookahead.py`, replace lines 586-593:

```python
        warm_mode = getattr(self, '_warm_start_mode', 'none')
        warm_range = getattr(self, '_warm_start_range', None)
        if warm_range is not None:
            warm_range = _to_follow_through_units(warm_range, self.tree.board)

        if warm_mode == 'conservative' and self.gadget is not None and warm_range is not None:
            b = settings.warm_start_b
            # "Uniform" in follow-through units is always-follow, not 1/N.
            always_follow = card_tools.get_possible_hand_indexes(self.tree.board)
            blended = (b * warm_range + (1 - b) * always_follow).clamp(max=1.0)
            self.gadget.set_warm_start_range(blended)
```

The aggressive branch at lines 602-605 needs no edit — `warm_range` is now already on the gadget's scale.

- [ ] **Step 6: Add the integration regression test**

Append to `tests/test_warm_start_units.py`:

```python
def test_aggressive_warm_start_reconstructs_a_real_range():
    """Regression: the reconstructed opponent range topped out at ~0.10.

    Solved on the river so the test needs no neural network and stays fast.
    """
    from deepstack.solver.resolving import Resolving
    from deepstack.solver.tree_builder import Node
    from deepstack.settings import Players

    board = card_tools.string_to_board('Kd8s3h2c9d')
    node = Node()
    node.board = board
    node.street = settings.RIVER
    node.current_player = Players.P2
    node.bets = torch.tensor([600.0, 600.0], dtype=settings.dtype,
                             device=settings.device)
    node.num_actions_this_round = 0

    player_range = card_tools.get_uniform_range(board)
    opponent_cfvs = torch.zeros(card_tools.HAND_COUNT,
                                dtype=settings.dtype, device=settings.device)

    resolving = Resolving(force_hand_level=True, use_native=False)
    resolving.resolve(node, player_range, opponent_cfvs,
                      warm_start_mode='aggressive',
                      warm_start_range=card_tools.get_uniform_range(board))

    opponent_range = resolving.get_opponent_range()
    assert opponent_range.max().item() > 0.5, (
        f'opponent range collapsed to {opponent_range.max().item():.3f}; '
        f'warm start is still being blended in distribution units')
```

- [ ] **Step 7: Run it**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_warm_start_units.py -q`
Expected: 4 passed.

- [ ] **Step 8: Verify nothing else regressed**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/ -q 2>&1 | tail -5`
Expected: same failure count as recorded at the end of Task 1.

- [ ] **Step 9: Commit**

```bash
git add deepstack/solver/lookahead.py tests/test_warm_start_units.py
git commit -m "fix(solver): put warm-start range on the gadget's follow-through scale"
```

---

### Task 3: Carry raise-legality state through `DeepStackPlayer.act`

`play/player.py` leaves `last_full_raise_size` and `acted_since_last_full_raise` at their `Node()` defaults, so the terminal and ACPC front ends model a reopened pot after a short all-in. `services/bot/engines.state_to_node` gets this right; the two front ends must agree.

**Files:**
- Modify: `deepstack/play/player.py:74-87`
- Modify: `deepstack/play/game_manager.py:186-188` and `:262-268`
- Test: `tests/test_player_node_state.py`

**Interfaces:**
- Consumes: `settings.big_blind`, `BetSizing.get_possible_bets(node)`.
- Produces: `DeepStackPlayer._build_node(board, bets, street, current_player, num_actions_this_round, last_full_raise_size, acted_since_last_full_raise) -> Node`. Both extra arguments accept `None` and then fall back to `settings.big_blind` / `[False, False]`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_player_node_state.py`:

```python
"""A short all-in does not reopen betting — the node must say so.

P1 bets to 1000 (a full 900 raise over the 100 big blind). P2 shoves to 1200,
which is only a 200 increment: not a full raise. P1 has already acted since
the last full raise, so P1 may only call or fold. With the Node() defaults
(min raise = BB, nobody has acted) the tree would offer P1 a re-raise.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.settings import Players
from deepstack.play.player import DeepStackPlayer
from deepstack.solver.bet_sizing import BetSizing


def test_short_all_in_does_not_reopen_betting():
    node = DeepStackPlayer._build_node(
        board=[],
        bets=[1000, 1200],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=2,
        last_full_raise_size=900.0,
        acted_since_last_full_raise=[True, False],
    )

    assert BetSizing().get_possible_bets(node).numel() == 0


def test_defaults_match_previous_behaviour():
    node = DeepStackPlayer._build_node(
        board=[],
        bets=[50, 100],
        street=settings.PREFLOP,
        current_player=Players.P1,
        num_actions_this_round=0,
    )

    assert node.last_full_raise_size == float(settings.big_blind)
    assert node.acted_since_last_full_raise == [False, False]


def test_matches_bot_service_node():
    """The two front ends must build the same root for the same state."""
    from deepstack.services.bot.engines import state_to_node
    from deepstack.services.bot.hand_replay import replay_hand

    state = replay_hand([], [
        {'actor': Players.P1, 'action': 'raise', 'amount': 1000},
        {'actor': Players.P2, 'action': 'raise', 'amount': 1200},
    ])
    service_node = state_to_node(state)

    player_node = DeepStackPlayer._build_node(
        board=[],
        bets=list(state.bets),
        street=state.street,
        current_player=state.current_player,
        num_actions_this_round=state.num_actions_this_round,
        last_full_raise_size=state.last_full_raise_size,
        acted_since_last_full_raise=list(state.acted_since_last_full_raise),
    )

    assert player_node.last_full_raise_size == service_node.last_full_raise_size
    assert (player_node.acted_since_last_full_raise
            == service_node.acted_since_last_full_raise)
    assert torch.allclose(player_node.bets, service_node.bets)
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_player_node_state.py -q`
Expected: FAIL with `AttributeError: type object 'DeepStackPlayer' has no attribute '_build_node'`.

- [ ] **Step 3: Replace `DeepStackPlayer.act` in `deepstack/play/player.py`**

Replace lines 74-87 with:

```python
    @staticmethod
    def _build_node(board: list, bets: list, street: int,
                    current_player: int,
                    num_actions_this_round: int = 0,
                    last_full_raise_size: float = None,
                    acted_since_last_full_raise: list = None) -> Node:
        """Lookahead root for a public state.

        The last two arguments carry no-limit raise legality. Leaving them at
        the Node() defaults claims the pot is always reopened and the minimum
        raise is always one big blind, which is wrong after a short all-in.
        services/bot/engines.state_to_node builds the same node from a
        replayed state; the two must not diverge.
        """
        node = Node()
        node.board = card_tools.canonicalize_board(
            torch.tensor(board, dtype=torch.long))
        node.street = street
        node.current_player = current_player
        node.bets = torch.tensor(bets, dtype=settings.dtype,
                                 device=settings.device)
        node.terminal = False
        node.num_actions_this_round = int(num_actions_this_round)
        node.last_full_raise_size = float(
            settings.big_blind if last_full_raise_size is None
            else last_full_raise_size)
        node.acted_since_last_full_raise = (
            [False, False] if acted_since_last_full_raise is None
            else [bool(x) for x in acted_since_last_full_raise])
        return node

    def act(self, board: list, bets: list, street: int,
            current_player: int,
            num_actions_this_round: int = 0,
            last_full_raise_size: float = None,
            acted_since_last_full_raise: list = None) -> dict:
        assert current_player == self.position, \
            f"Not our turn: current_player={current_player}, position={self.position}"

        node = self._build_node(board, bets, street, current_player,
                                num_actions_this_round,
                                last_full_raise_size,
                                acted_since_last_full_raise)
        return self.resolver.compute_action(node)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_player_node_state.py -q`
Expected: 3 passed.

- [ ] **Step 5: Pass the state from `game_manager`**

In `deepstack/play/game_manager.py`, replace the `act` call at lines 262-268:

```python
        action = players[cp].act(
            board=game.board,
            bets=bets_list,
            street=game.street,
            current_player=cp,
            num_actions_this_round=game.actions_this_street,
            last_full_raise_size=game.last_full_raise_size,
            acted_since_last_full_raise=[
                game.acted_since_last_full_raise[Players.P1],
                game.acted_since_last_full_raise[Players.P2],
            ],
        )
```

And widen `HumanPlayer.act` at lines 186-188 so it accepts them:

```python
    def act(self, board, bets, street, current_player,
            num_actions_this_round: int = 0,
            last_full_raise_size: float = None,
            acted_since_last_full_raise: list = None) -> dict:
```

- [ ] **Step 6: Verify self-play still runs end to end**

Run: `PYTHONPATH=. venv/bin/python scripts/play.py --mode selfplay --hands 1 2>&1 | tail -12`
Expected: one hand completes with a `Result:` line and no traceback.

- [ ] **Step 7: Verify the suite**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/ -q 2>&1 | tail -5`
Expected: same failure count as Task 1.

- [ ] **Step 8: Commit**

```bash
git add deepstack/play/player.py deepstack/play/game_manager.py tests/test_player_node_state.py
git commit -m "fix(play): carry raise-legality state into the lookahead root"
```

---

### Task 4: Raw-sample inventory report

**Files:**
- Create: `scripts/inventory_raw.py`

**Interfaces:**
- Consumes: `data_generation.iter_raw_batches(prefix) -> Iterator[(path, dict)]` where the dict has keys `board, p1_range, p2_range, p1_cfv, p2_cfv, pot`; `bucketer.centroids_path(street)`.
- Produces: a printed report only. No importable API, no files written.

- [ ] **Step 1: Write the script**

Create `scripts/inventory_raw.py`:

```python
#!/usr/bin/env python3
"""Read-only inventory of the raw CFR samples.

Answers the questions the improvement plan depends on: how many samples
actually exist, how many distinct boards they cover, whether the pot
intervals are covered evenly, whether any board appears in BOTH the train and
valid split (which would make every reported validation loss optimistic), and
what the current bucket centroids were fit with.

    PYTHONPATH=. venv/bin/python scripts/inventory_raw.py --street turn
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.datagen.data_generation import iter_raw_batches

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}
_POT_EDGES = [100, 200, 400, 2000, 6000, 19951]


def _scan(prefix):
    """-> (n_samples, board_keys set, pot Counter over _POT_EDGES bins)."""
    n = 0
    boards = set()
    pots = Counter()
    for _path, d in iter_raw_batches(prefix):
        n += int(d['pot'].shape[0])
        for row in d['board']:
            boards.add(tuple(int(c) for c in row.tolist()))
        for p in d['pot'].tolist():
            idx = int(np.searchsorted(_POT_EDGES, p, side='right')) - 1
            pots[max(0, min(idx, len(_POT_EDGES) - 2))] += 1
    return n, boards, pots


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--data-dir', default=settings.train_data_directory)
    args = p.parse_args()

    street = _STREETS[args.street]
    print(f'=== raw inventory: {args.street} ===')

    splits = {}
    for split in ('train', 'valid'):
        prefix = os.path.join(args.data_dir, f'{args.street}_{split}')
        n, boards, pots = _scan(prefix)
        splits[split] = (n, boards)
        print(f'\n[{split}] {n} samples over {len(boards)} distinct boards')
        if n:
            for i in range(len(_POT_EDGES) - 1):
                lo, hi = _POT_EDGES[i], _POT_EDGES[i + 1]
                print(f'    pot [{lo:5d}, {hi:5d}): {pots[i]:8d} '
                      f'({100.0 * pots[i] / n:5.1f} %)')

    overlap = splits['train'][1] & splits['valid'][1]
    total = splits['train'][0] + splits['valid'][0]
    print(f'\ntotal samples: {total}')
    if overlap:
        print(f'*** LEAKAGE: {len(overlap)} boards appear in BOTH splits; '
              f'every reported validation loss is optimistic ***')
    else:
        print('board split is clean: no board appears in both splits')

    path = bucketer.centroids_path(street)
    if os.path.exists(path):
        d = np.load(path)
        print(f'\ncentroids {path}')
        print(f'    shape={d["centroids"].shape} k={int(d["k"][0])} '
              f'n_bins={int(d["n_bins"][0])} seed={int(d["seed"][0])}')
        print('    NOTE: the fit board set is not recorded in the file. If '
              'these were fit with the default --n-boards 200 random boards '
              'rather than --all-canonical, refitting is a cheap first '
              'candidate scheme.')
    else:
        print(f'\nno centroids at {path}')


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run it against whatever raws are present**

Run: `PYTHONPATH=. venv/bin/python scripts/inventory_raw.py --street turn`
Expected: with no raws restored yet, `0 samples over 0 distinct boards` for both splits and a centroid summary. No traceback. Once the 41.6 GiB of turn raws are restored, re-run and record the real numbers — they are the input to the Task 7 gate.

- [ ] **Step 3: Commit**

```bash
git add scripts/inventory_raw.py
git commit -m "feat(eval): add read-only raw sample inventory report"
```

---

### Task 5: Bucketing-floor metric

The error a **perfect** network still suffers under a given bucketing: collapse card-level CFVs to bucket values, broadcast back, compare. Measured in *card* space — the network's own validation loss lives in *bucket* space, where a perfect net is zero by construction, so the two are separate additive contributions and must not be compared to each other.

**Files:**
- Create: `deepstack/eval/__init__.py` (empty)
- Create: `deepstack/eval/abstraction.py`
- Test: `tests/test_abstraction_floor.py`

**Interfaces:**
- Consumes: `BucketConversion(bucket_count).set_board(board)`, `.card_value_to_bucket_value(card_value, card_range)`, `.bucket_value_to_card_value(bucket_value)`; `card_tools.get_possible_hand_indexes(board)`.
- Produces:
  - `deepstack.eval.abstraction.sample_floor(conv, board, ranges, cfvs, pot) -> dict` with keys `mae`, `huber`, `n_hands`, all pot-normalized floats.
  - `deepstack.eval.abstraction.board_coverage(board, bucket_count) -> dict` with keys `distinct`, `max_hands_per_bucket`, `n_hands`.
  - `deepstack.eval.abstraction.cross_board_consistency(boards, bucket_count) -> dict` with keys `mean_pearson`, `n_pairs`.

**Why the third function exists.** A scheme that populates every bucket on
every board drives `sample_floor` to ~0 by construction — roughly one hand
per bucket loses nothing in the round trip. Floor alone would therefore
select such a scheme automatically without proving anything. The trade it
makes is on the other axis: with no board input, the network can only use a
bucket index that means the same thing on every board.
`cross_board_consistency` measures exactly that, reusing the Pearson-of-
strength-profiles metric already in `tests/test_bucketing_consistency.py`.
Both numbers are needed to compare schemes honestly.

- [ ] **Step 1: Write the failing test**

Create `tests/test_abstraction_floor.py`:

```python
"""The bucketing floor is the error a perfect network cannot avoid."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.eval import abstraction


def _fixture(board):
    conv = BucketConversion(bucket_count=settings.bucket_count)
    conv.set_board(board)
    mask = card_tools.get_possible_hand_indexes(board)
    ranges = torch.stack([card_tools.get_uniform_range(board)] * 2)
    return conv, mask, ranges


def test_constant_values_have_zero_floor():
    """Every hand sharing one value is representable by any bucketing."""
    board = card_tools.string_to_board('Kd8s3h2c')
    conv, mask, ranges = _fixture(board)
    cfvs = torch.stack([mask * 7.0, mask * -7.0])

    out = abstraction.sample_floor(conv, board, ranges, cfvs, pot=600.0)

    assert out['mae'] < 1e-5, f"expected 0, got {out['mae']}"


def test_hand_dependent_values_have_positive_floor():
    """Values that vary inside a bucket cannot survive the round trip."""
    board = card_tools.string_to_board('Kd8s3h2c')
    conv, mask, ranges = _fixture(board)
    varying = torch.arange(card_tools.HAND_COUNT, dtype=settings.dtype,
                           device=settings.device) * mask
    cfvs = torch.stack([varying, -varying])

    out = abstraction.sample_floor(conv, board, ranges, cfvs, pot=600.0)

    assert out['mae'] > 0.0
    assert out['n_hands'] == int(mask.sum().item())


def test_coverage_reports_reachable_buckets():
    board = card_tools.string_to_board('Kd8s3h2c')

    out = abstraction.board_coverage(board, settings.bucket_count)

    assert 0 < out['distinct'] <= settings.bucket_count
    assert out['max_hands_per_bucket'] >= 1
    assert out['n_hands'] == int(
        card_tools.get_possible_hand_indexes(board).sum().item())


def test_cross_board_consistency_is_high_for_the_global_scheme():
    """Bucket b must mean the same strength on every board — the network
    has no board input. The current global clustering is built for this, so
    it is the calibration point for the metric itself."""
    boards = [card_tools.string_to_board(s) for s in
              ('Kd8s3h2c', '7h7d2c9s', 'AhTh4d5c')]

    out = abstraction.cross_board_consistency(boards, settings.bucket_count)

    assert out['n_pairs'] == 3
    assert out['mean_pearson'] > 0.5, (
        f"global buckets should be board-consistent, got "
        f"{out['mean_pearson']:.3f}")
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_abstraction_floor.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'deepstack.eval'`.

- [ ] **Step 3: Create the package marker**

Create `deepstack/eval/__init__.py` as an empty file. (Every subpackage imports `settings`; an eager import here would close a cycle — keep it empty, same rule as `deepstack/__init__.py`.)

- [ ] **Step 4: Write the implementation**

Create `deepstack/eval/abstraction.py`:

```python
"""How much accuracy a bucketing scheme throws away, before any training.

The value network predicts BUCKET counterfactual values; the solver consumes
CARD values, obtained by broadcasting each bucket's value back to its member
hands. Any variation between hands sharing a bucket is therefore lost no
matter how good the network is. This module measures exactly that loss, so
candidate bucketing schemes can be ranked against preserved raw samples
without training anything.

The number is NOT comparable to the network's validation loss: that one is
measured in bucket space, where a perfect network scores zero by
construction. These are two separate contributions to the error the solver
actually sees.
"""

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

_HUBER = torch.nn.SmoothL1Loss(reduction='none')


def sample_floor(conv, board: torch.Tensor, ranges: torch.Tensor,
                 cfvs: torch.Tensor, pot: float) -> dict:
    """Round-trip error for one raw sample, in units of the pot.

    Args:
        conv: a BucketConversion already set to ``board``.
        board: (n_board_cards,) long tensor.
        ranges: (2, 1326) card-level ranges, as stored in the raw sample.
        cfvs: (2, 1326) card-level counterfactual values in chips.
        pot: min(bets) for the sample, in chips.

    Returns:
        {'mae', 'huber', 'n_hands'} — mae and huber are pot-normalized.
    """
    mask = card_tools.get_possible_hand_indexes(board)
    valid = mask > 0
    n_hands = int(valid.sum().item())
    if n_hands == 0:
        return {'mae': 0.0, 'huber': 0.0, 'n_hands': 0}

    scale = max(float(pot), 1.0)
    mae_sum = 0.0
    huber_sum = 0.0
    for player in range(settings.player_count):
        true_values = cfvs[player] / scale
        # Exactly the projection bucketize_samples.py applies to targets.
        bucket_values = conv.card_value_to_bucket_value(true_values,
                                                        ranges[player])
        # Exactly what the solver does with a network's output.
        round_tripped = conv.bucket_value_to_card_value(bucket_values)

        error = (round_tripped - true_values)[valid]
        mae_sum += error.abs().mean().item()
        huber_sum += _HUBER(round_tripped[valid],
                            true_values[valid]).mean().item()

    return {
        'mae': mae_sum / settings.player_count,
        'huber': huber_sum / settings.player_count,
        'n_hands': n_hands,
    }


def board_coverage(board: torch.Tensor, bucket_count: int) -> dict:
    """How much of the bucket space this board can actually reach.

    A scheme with 1000 buckets that only ever reaches 82 of them on a given
    board has an effective resolution of 82, and hands crowded into one
    bucket are forced to share a single value.
    """
    buckets = bucketer.compute_buckets(board)
    valid = buckets[buckets >= 0].to(torch.long)
    if valid.numel() == 0:
        return {'distinct': 0, 'max_hands_per_bucket': 0, 'n_hands': 0}
    counts = torch.bincount(valid, minlength=bucket_count)
    populated = counts[counts > 0]
    return {
        'distinct': int(populated.numel()),
        'max_hands_per_bucket': int(populated.max().item()),
        'n_hands': int(valid.numel()),
    }


def cross_board_consistency(boards: list, bucket_count: int) -> dict:
    """Does bucket b mean the same hand strength on every board?

    The value network has no board input, so a bucket index is only usable
    if its meaning is board-independent. This is the counterweight to
    sample_floor: a scheme that fills every bucket on every board scores a
    perfect floor by construction, and pays for it here.

    Method (same as tests/test_bucketing_consistency.py): profile each board
    as bucket index -> mean hand strength of its members, then average the
    Pearson correlation over every board pair on their shared buckets.
    """
    import numpy as np
    from deepstack.cards import evaluator

    profiles = []
    for board in boards:
        buckets = bucketer.compute_buckets(board).cpu().numpy()
        strengths = evaluator.batch_hand_strength(board).detach().cpu().numpy()
        valid = buckets >= 0
        labels, values = buckets[valid], strengths[valid]
        profile = np.full(bucket_count, np.nan)
        for b in np.unique(labels):
            profile[int(b)] = values[labels == b].mean()
        profiles.append(profile)

    correlations = []
    for i in range(len(profiles)):
        for j in range(i + 1, len(profiles)):
            a, b = profiles[i], profiles[j]
            shared = ~(np.isnan(a) | np.isnan(b))
            # Two buckets in common cannot say anything about agreement.
            if shared.sum() >= 8:
                correlations.append(float(np.corrcoef(a[shared], b[shared])[0, 1]))

    return {
        'mean_pearson': float(np.mean(correlations)) if correlations else float('nan'),
        'n_pairs': len(correlations),
    }
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_abstraction_floor.py -q`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add deepstack/eval/__init__.py deepstack/eval/abstraction.py tests/test_abstraction_floor.py
git commit -m "feat(eval): measure the accuracy a bucketing scheme discards"
```

---

### Task 6: Full-coverage bucket assignment modes

Direct requirement from the project owner: every one of the 1000 buckets must
be reachable on every board. Today ~82 are. Two assignment modes deliver
that; both keep `compute_buckets`'s existing signature so nothing downstream
changes.

Read the design note in the spec before starting — full coverage is a
trade, not a free win, and Task 5's `cross_board_consistency` exists to price
the other side of it.

**Files:**
- Create: `deepstack/buckets/coverage_modes.py`
- Test: `tests/test_coverage_modes.py`

**Interfaces:**
- Consumes: `card_tools.get_possible_hand_indexes(board)`, `evaluator.batch_hand_strength(board) -> (1326,) float`, `bucketer.load_centroids(street)`, `bucketer._build_strength_cdfs(board, valid_indices) -> (n_valid, 50) float32`.
- Produces:
  - `deepstack.buckets.coverage_modes.rank_buckets(board, bucket_count) -> torch.LongTensor (1326,)` — `-1` for impossible hands, otherwise a bucket index; **every** index in `[0, bucket_count)` is populated whenever `n_valid >= bucket_count`.
  - `deepstack.buckets.coverage_modes.balanced_buckets(board, bucket_count, centroids) -> torch.LongTensor (1326,)` — same contract, but assignment respects the global centroids under a per-bucket quota.

- [ ] **Step 1: Write the failing test**

Create `tests/test_coverage_modes.py`:

```python
"""Assignment modes where every board reaches every bucket."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools, evaluator
from deepstack.buckets import bucketer
from deepstack.buckets import coverage_modes

_BOARD = 'Kd8s3h2c'


def _valid(board):
    return card_tools.get_possible_hand_indexes(board) > 0


def test_rank_buckets_populate_every_bucket():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count

    buckets = coverage_modes.rank_buckets(board, k)

    used = torch.unique(buckets[buckets >= 0])
    assert used.numel() == k, f'{used.numel()} of {k} buckets populated'
    assert int(used.min()) == 0 and int(used.max()) == k - 1


def test_rank_buckets_mark_impossible_hands():
    board = card_tools.string_to_board(_BOARD)
    buckets = coverage_modes.rank_buckets(board, settings.bucket_count)
    valid = _valid(board)

    assert (buckets[~valid] == -1).all()
    assert (buckets[valid] >= 0).all()


def test_rank_buckets_are_monotone_in_hand_strength():
    """Bucket index must track strength, or the index means nothing across
    boards — the failure that made per-board k-means unusable before."""
    board = card_tools.string_to_board(_BOARD)
    buckets = coverage_modes.rank_buckets(board, settings.bucket_count)
    valid = _valid(board)
    strength = evaluator.batch_hand_strength(board).to(settings.device)

    b = buckets[valid].to(torch.float32)
    s = strength[valid]
    correlation = torch.corrcoef(torch.stack([b, s]))[0, 1].item()
    assert correlation > 0.99, f'rank/strength correlation {correlation:.4f}'


def test_balanced_buckets_populate_every_bucket():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count
    centroids = bucketer.load_centroids(settings.TURN)

    buckets = coverage_modes.balanced_buckets(board, k, centroids)

    used = torch.unique(buckets[buckets >= 0])
    assert used.numel() == k, f'{used.numel()} of {k} buckets populated'
    assert (buckets[~_valid(board)] == -1).all()


def test_balanced_buckets_respect_the_quota():
    board = card_tools.string_to_board(_BOARD)
    k = settings.bucket_count
    centroids = bucketer.load_centroids(settings.TURN)

    buckets = coverage_modes.balanced_buckets(board, k, centroids)

    counts = torch.bincount(buckets[buckets >= 0], minlength=k)
    n_valid = int(_valid(board).sum())
    quota = -(-n_valid // k)  # ceil
    assert int(counts.max()) <= quota
    assert int(counts.min()) >= 1
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_coverage_modes.py -q`
Expected: FAIL with `ImportError: cannot import name 'coverage_modes'`.

- [ ] **Step 3: Write `deepstack/buckets/coverage_modes.py`**

```python
"""Bucket assignments where every board populates every bucket.

The default global clustering fixes each bucket's meaning in feature space,
so a board only reaches the centroids its own hands sit near — measured at
52-162 of 1000, with up to 159 hands forced to share one value. These two
modes trade that fixed absolute meaning for full coverage:

    rank_buckets      equal-population quantiles of hand strength on this
                      board. Exactly one bucket per ~1.2 hands, so the
                      round-trip through bucket space loses almost nothing.
                      Bucket b means "the b-th strength quantile HERE",
                      which is comparable across boards in rank but not in
                      absolute equity.

    balanced_buckets  keeps the global centroids, but assigns hands under a
                      per-bucket quota so none stays empty. Closer to the
                      original meaning; the quota is what forces coverage.

Neither is free: see cross_board_consistency in deepstack/eval/abstraction.py
for the metric that prices what full coverage gives up.
"""

import numpy as np
import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.cards import evaluator

HC = card_tools.HAND_COUNT


def _valid_indices(board: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(
        card_tools.get_possible_hand_indexes(board) > 0).flatten()


def rank_buckets(board: torch.Tensor, bucket_count: int) -> torch.Tensor:
    """Equal-population strength quantiles; every bucket is populated."""
    out = torch.full((HC,), -1, dtype=torch.long, device=settings.device)
    valid = _valid_indices(board)
    n = int(valid.numel())
    if n == 0:
        return out

    strength = evaluator.batch_hand_strength(board).to(settings.device)[valid]
    # Stable sort so equal-strength hands get consecutive indices rather
    # than an arbitrary interleaving that would differ run to run.
    order = torch.argsort(strength, stable=True)

    # Spread n hands over bucket_count buckets as evenly as the counts allow.
    # With n >= bucket_count every bucket receives at least one hand.
    positions = torch.arange(n, device=settings.device, dtype=torch.long)
    assigned = (positions * bucket_count) // max(n, 1)
    assigned.clamp_(max=bucket_count - 1)

    out[valid[order]] = assigned
    return out


def balanced_buckets(board: torch.Tensor, bucket_count: int,
                     centroids: np.ndarray) -> torch.Tensor:
    """Nearest-centroid assignment under a per-bucket quota.

    Greedy by increasing distance: each (hand, bucket) pair is considered
    best-first, and a pair is taken when the hand is still unassigned and the
    bucket is below quota. That fills every bucket while keeping each hand as
    close to its preferred centroid as the quota allows.
    """
    from deepstack.buckets.bucketer import _build_strength_cdfs

    out = torch.full((HC,), -1, dtype=torch.long, device=settings.device)
    valid = _valid_indices(board)
    n = int(valid.numel())
    if n == 0:
        return out

    features = _build_strength_cdfs(board, valid.cpu().numpy())  # (n, n_bins)
    # Earth-mover distance between CDFs is the L1 gap between them, which is
    # what the global k-means minimizes — keep the same measure here.
    distances = np.abs(features[:, None, :] - centroids[None, :, :]).mean(axis=2)

    quota = -(-n // bucket_count)  # ceil
    taken = np.zeros(bucket_count, dtype=np.int32)
    assigned = np.full(n, -1, dtype=np.int64)

    flat = np.argsort(distances, axis=None)
    for pair in flat:
        hand, bucket = divmod(int(pair), bucket_count)
        if assigned[hand] >= 0 or taken[bucket] >= quota:
            continue
        assigned[hand] = bucket
        taken[bucket] += 1
        if taken.sum() == n:
            break

    out[valid] = torch.from_numpy(assigned).to(settings.device)
    return out
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_coverage_modes.py -q`
Expected: 5 passed. `balanced_buckets` sorts a 1176x1000 distance matrix, which takes a few seconds — that is expected, and it is why the bench caches per board.

- [ ] **Step 5: Measure what full coverage costs on the consistency axis**

Run:

```bash
PYTHONPATH=. venv/bin/python - <<'PY'
import torch
from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer, coverage_modes
from deepstack.eval import abstraction

boards = [card_tools.string_to_board(s)
          for s in ('Kd8s3h2c', '7h7d2c9s', 'AhTh4d5c', '2s5d9hJc')]
print('global   :', abstraction.cross_board_consistency(boards, settings.bucket_count))

_orig = bucketer.compute_buckets
bucketer.compute_buckets = lambda b: coverage_modes.rank_buckets(b, settings.bucket_count)
print('rank1000 :', abstraction.cross_board_consistency(boards, settings.bucket_count))
bucketer.compute_buckets = _orig
PY
```

Record both numbers in the commit message. This is the evidence for whether
full coverage is worth its cost; do not editorialise, just report it.

- [ ] **Step 6: Commit**

```bash
git add deepstack/buckets/coverage_modes.py tests/test_coverage_modes.py
git commit -m "feat(buckets): add full-coverage assignment modes"
```

---

### Task 7: Abstraction bench CLI

Ranks candidate schemes against preserved raws. A scheme is a directory holding `{street}_centroids.npz` plus a bucket count; the bench points `settings.bucket_directory` at it and resets the bucketer caches, so no production code needs a test hook.

**Files:**
- Create: `bench/abstraction_floor.py`

**Interfaces:**
- Consumes: `abstraction.sample_floor`, `abstraction.board_coverage`, `data_generation.iter_raw_batches`, `bucketer.reset_centroid_cache()`, `bucketer.reset_bucket_table_cache()`, `bucketer.fit_global_buckets(street, n_boards, max_fit_points, k, all_canonical, save)`.
- Produces: printed table only.

- [ ] **Step 1: Write the bench**

Create `bench/abstraction_floor.py`:

```python
#!/usr/bin/env python3
"""Rank bucketing schemes on preserved raw samples — no training required.

Each scheme is fit (or reused) into its own scratch directory, then scored on
a held-out slice of raw samples. Reports the round-trip error a perfect
network could not avoid, plus how much of the bucket space each board reaches.

    PYTHONPATH=. venv/bin/python bench/abstraction_floor.py \
        --street turn --samples 400 --schemes baseline,canonical,k2000

Schemes:
    baseline      the centroids currently in data/buckets (no refit)
    canonical     k=1000 refit over all canonical boards instead of 200 random
    kNNNN         refit with k=NNNN over all canonical boards
    rank1000      every board populates all 1000 buckets (strength quantiles)
    balanced1000  every board populates all 1000 buckets (quota'd centroids)

The last two report a floor near zero BY CONSTRUCTION — roughly one hand per
bucket loses nothing in the round trip. Read their `consistency` column
alongside it: that is the axis they pay on, and a scheme has to be good on
both.
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.buckets import bucketer
from deepstack.buckets import bucket_conversion
from deepstack.buckets import coverage_modes
from deepstack.buckets.bucket_conversion import BucketConversion
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import iter_raw_batches
from deepstack.eval import abstraction

_STREETS = {'flop': settings.FLOP, 'turn': settings.TURN}
_SCRATCH = 'data/cache/abstraction_bench'


def _load_samples(prefix, limit):
    """-> list of (board, ranges (2,1326), cfvs (2,1326), pot)."""
    import torch
    out = []
    for _path, d in iter_raw_batches(prefix):
        n = int(d['pot'].shape[0])
        for i in range(n):
            board = d['board'][i].to(torch.long)
            ranges = torch.stack([d['p1_range'][i], d['p2_range'][i]]).to(
                settings.device, settings.dtype)
            cfvs = torch.stack([d['p1_cfv'][i], d['p2_cfv'][i]]).to(
                settings.device, settings.dtype)
            out.append((board, ranges, cfvs, float(d['pot'][i])))
            if len(out) >= limit:
                return out
    return out


_ORIGINAL_COMPUTE_BUCKETS = bucketer.compute_buckets


def _activate(scheme_dir, bucket_count, mode=None, street=None):
    """Point the whole bucketing stack at one scheme.

    Full-coverage modes are installed by swapping bucketer.compute_buckets,
    which is the single funnel every consumer (BucketConversion, the bench's
    own coverage call) goes through — so no production code needs a hook.
    """
    settings.bucket_directory = scheme_dir
    settings.bucket_count = bucket_count
    bucketer.BUCKET_COUNT = bucket_count
    bucketer.reset_centroid_cache()
    bucketer.reset_bucket_table_cache()
    # BucketConversion caches its matrices by (board_key, bucket_count) only,
    # NOT by scheme. Without this the second scheme silently reuses the
    # first's matrices and every scheme scores identically — verified: the
    # NN-input slot count came back 115/115/115 for three different schemes
    # until this cache was cleared, then 115/1000/1000.
    bucket_conversion._BUCKET_CONVERSION_CACHE.clear()

    if mode == 'rank':
        bucketer.compute_buckets = (
            lambda board: coverage_modes.rank_buckets(board, bucket_count))
    elif mode == 'balanced':
        centroids = bucketer.load_centroids(street)
        bucketer.compute_buckets = (
            lambda board: coverage_modes.balanced_buckets(
                board, bucket_count, centroids))
    else:
        bucketer.compute_buckets = _ORIGINAL_COMPUTE_BUCKETS


def _prepare(scheme, street, street_name):
    """-> (scheme_dir, bucket_count, mode). Fits centroids if needed."""
    if scheme == 'baseline':
        return 'data/buckets/', 1000, None
    if scheme == 'rank1000':
        return 'data/buckets/', 1000, 'rank'
    if scheme == 'balanced1000':
        return 'data/buckets/', 1000, 'balanced'

    scheme_dir = os.path.join(_SCRATCH, scheme) + os.sep
    k = 1000 if scheme == 'canonical' else int(scheme[1:])
    target = os.path.join(scheme_dir, f'{street_name}_centroids.npz')
    if os.path.exists(target):
        print(f'  reusing {target}')
        return scheme_dir, k, None

    os.makedirs(scheme_dir, exist_ok=True)
    _activate(scheme_dir, k)
    print(f'  fitting k={k} over all canonical {street_name} boards '
          f'(slow, one-off)...')
    bucketer.fit_global_buckets(street, k=k, all_canonical=True,
                                save=True, verbose=True)
    return scheme_dir, k, None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--street', choices=sorted(_STREETS), required=True)
    p.add_argument('--samples', type=int, default=400)
    p.add_argument('--schemes',
                   default='baseline,rank1000,balanced1000,canonical,k2000,k4000')
    p.add_argument('--data-dir', default=settings.train_data_directory)
    p.add_argument('--clean', action='store_true',
                   help='Delete previously fitted scratch centroids first.')
    args = p.parse_args()

    street = _STREETS[args.street]
    if args.clean and os.path.isdir(_SCRATCH):
        shutil.rmtree(_SCRATCH)

    prefix = os.path.join(args.data_dir, f'{args.street}_valid')
    samples = _load_samples(prefix, args.samples)
    if not samples:
        raise SystemExit(
            f'No raw samples at {prefix}_*.raw.pt. Restore them first; '
            f'the bench scores schemes against real solved situations.')
    print(f'scoring {len(samples)} held-out samples\n')

    original_dir = settings.bucket_directory
    original_k = settings.bucket_count
    rows = []
    try:
        for scheme in args.schemes.split(','):
            scheme = scheme.strip()
            if not scheme:
                continue
            print(f'--- {scheme} ---')
            scheme_dir, k, mode = _prepare(scheme, street, args.street)
            _activate(scheme_dir, k, mode=mode, street=street)

            convs = {}
            mae = huber = 0.0
            distinct = max_per = 0.0
            boards_seen = []
            for board, ranges, cfvs, pot in samples:
                key = card_tools.board_to_key(board)
                conv = convs.get(key)
                if conv is None:
                    conv = BucketConversion(bucket_count=k)
                    conv.set_board(board)
                    convs[key] = conv
                    cov = abstraction.board_coverage(board, k)
                    boards_seen.append(board)
                    distinct += cov['distinct']
                    max_per += cov['max_hands_per_bucket']
                out = abstraction.sample_floor(conv, board, ranges, cfvs, pot)
                mae += out['mae']
                huber += out['huber']

            # A fixed 16-board panel, not the first N sample boards: the
            # consistency figure has to rest on the same evidentiary base for
            # every scheme, and 16 boards was measured to give the sparse
            # baseline enough qualifying pairs to mean something.
            panel = boards_seen[:16]
            cons = abstraction.cross_board_consistency(panel, k)
            possible = len(panel) * (len(panel) - 1) // 2

            n = len(samples)
            b = max(len(boards_seen), 1)
            rows.append((scheme, k, mae / n, huber / n, distinct / b,
                         max_per / b, cons['mean_pearson'],
                         cons['n_pairs'], possible))
    finally:
        _activate(original_dir, original_k)

    print(f'\n{"scheme":<14}{"k":>6}{"floor MAE":>11}{"floor Huber":>13}'
          f'{"buckets/board":>15}{"max hands/bkt":>15}{"consistency":>13}'
          f'{"pairs":>13}')
    for (scheme, k, mae, huber, distinct, max_per,
         consistency, n_pairs, possible) in rows:
        share = f'{n_pairs}/{possible}'
        low = ' *' if possible and n_pairs < 0.5 * possible else ''
        print(f'{scheme:<14}{k:>6}{mae:>11.4f}{huber:>13.5f}'
              f'{distinct:>15.0f}{max_per:>15.0f}{consistency:>13.3f}'
              f'{share:>13}{low}')
    print('\nfloor is in units of the pot, measured in CARD space; it is not '
          'comparable to the network validation loss (bucket space).')
    print('consistency is the mean cross-board Pearson of bucket -> mean hand '
          'strength. Full-coverage schemes score a near-zero floor by '
          'construction, so judge them on this column too — the value net '
          'has no board input and can only use a board-independent index.')
    print('pairs is how many board pairs shared enough buckets to be '
          'compared at all, out of the possible pairs. A row marked * cleared '
          'fewer than half, so its consistency rests on a much weaker base '
          'than a row that cleared all of them — measured on the current '
          'scheme, boards populate 46-98 of 1000 buckets and a typical pair '
          'shares only ~11. Read consistency and pairs together or not at '
          'all; a high correlation over 8 shared buckets is not the same '
          'claim as the same correlation over 1000.')


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Verify it fails cleanly with no data**

Run: `PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn --samples 5 --schemes baseline`
Expected: `SystemExit` with the "Restore them first" message — not a traceback.

- [ ] **Step 2b: Prove the schemes are not being confused with each other**

Before trusting any comparison, confirm `_activate` really switches schemes.
Run this and check the three rows differ:

```bash
PYTHONPATH=. venv/bin/python - <<'PY'
import torch
from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer, bucket_conversion, coverage_modes
from deepstack.buckets.bucket_conversion import BucketConversion

BC = settings.bucket_count
board = card_tools.string_to_board('4h7s8hQh')

def slots(fn):
    orig = bucketer.compute_buckets
    if fn: bucketer.compute_buckets = fn
    bucket_conversion._BUCKET_CONVERSION_CACHE.clear()
    try:
        conv = BucketConversion(bucket_count=BC); conv.set_board(board)
        r = conv.card_range_to_bucket_range(card_tools.get_uniform_range(board))
        return int((r > 0).sum()), float(r.sum())
    finally:
        bucketer.compute_buckets = orig
        bucket_conversion._BUCKET_CONVERSION_CACHE.clear()

print('current  ', slots(None))
print('rank1000 ', slots(lambda b: coverage_modes.rank_buckets(b, BC)))
print('balanced ', slots(lambda b: coverage_modes.balanced_buckets(
    b, BC, bucketer.load_centroids(settings.TURN))))
PY
```

Expected: `current` reports roughly 50-115 non-zero input slots, both
full-coverage modes report 1000, and every row's range sum is 1.0000 (which
proves no probability mass went missing). If all three rows agree, the
conversion cache is not being cleared and every later number in this bench is
meaningless — fix that before going on.

- [ ] **Step 3: Verify against restored raws**

After the turn raws are on disk, run:
`PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn --samples 400 --schemes baseline`
Expected: a one-row table. The `buckets/board` column should land near 82 and `floor MAE` in the 0.04–0.15 band — those are the audit's measurements and confirm the bench agrees with them.

- [ ] **Step 4: Run the full sweep and record the winner**

Run: `PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn --samples 400 --schemes baseline,canonical,k2000,k4000,k8000`
Expected: one row per scheme. Record the whole table in the commit message.

Do NOT pick the winner by `floor MAE` alone. `rank1000` and `balanced1000` score a near-zero floor by construction — that is what full coverage buys, and it proves nothing on its own. A scheme is a candidate only if it is good on BOTH `floor MAE` and `consistency`; the value network has no board input, so a bucket index whose meaning drifts between boards is unusable however fine-grained it is.

Read `consistency` together with `pairs`, never alone. Measured on the current scheme: a board populates 46-98 of 1000 buckets, and across 66 real board pairs the shared-bucket count averages 11 (min 1, max 53) — so its correlation is computed over a handful of dimensions from a minority of pairs, while a full-coverage scheme's is computed over all 1000 from every pair. Those are not the same claim, and a row marked `*` is flagged precisely because its evidentiary base is weaker. A sparse scheme showing a high correlation on the few pairs that qualify has not been shown to be board-consistent overall.

Higher k additionally thins the training data per bucket, which this bench cannot see — Task 9's actual validation loss is the final arbiter.

- [ ] **Step 5: Commit**

```bash
git add bench/abstraction_floor.py
git commit -m "feat(bench): rank bucketing schemes against preserved raw samples"
```

---

### Task 8: Fixed strategy battery

Turns "did the bot get better?" into a diff. Each spot records range-weighted action frequencies; anchors are the audit's measurements that must not get worse.

**Files:**
- Create: `deepstack/eval/battery.py`
- Create: `scripts/run_battery.py`
- Test: `tests/test_battery.py`

**Interfaces:**
- Consumes: `DeepStackPlayer`, `ContinualResolving.compute_action`, `Resolving.get_possible_actions()`, `Resolving.resolve_results['strategy'] -> (n_actions, 1326)`.
- Produces:
  - `deepstack.eval.battery.SPOTS: list[dict]` — each `{'name': str, 'position': int, 'hole': str, 'line': list[dict], 'decision': dict}`. Every `line` entry and every `decision` is `{'board': str, 'bets': list[int], 'street': int, 'num_actions': int}`; `line` entries additionally carry `'action': int` (a chip amount, or `Actions.fold` / `Actions.ccall`).
  - `deepstack.eval.battery.action_frequencies(resolving, player_range) -> dict[str, float]` keyed `'fold' | 'call' | 'raise:<amount>'`.
  - `deepstack.eval.battery.ANCHORS: dict[str, tuple[str, float]]` — spot name → (metric key, upper bound).

- [ ] **Step 1: Write the failing test**

Create `tests/test_battery.py`:

```python
"""Range-weighted action frequencies must be a probability distribution."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Actions
from deepstack.eval import battery


class _FakeResolving:
    """Two hands, two actions: fold with the first, call with the second."""

    def __init__(self):
        n = card_tools.HAND_COUNT
        strategy = torch.zeros(2, n, dtype=settings.dtype,
                               device=settings.device)
        strategy[0, 0] = 1.0
        strategy[1, 1] = 1.0
        self.resolve_results = {'strategy': strategy}

    def get_possible_actions(self):
        return [Actions.fold, Actions.ccall]


def test_frequencies_sum_to_one_over_the_range():
    player_range = torch.zeros(card_tools.HAND_COUNT, dtype=settings.dtype,
                               device=settings.device)
    player_range[0] = 0.25
    player_range[1] = 0.75

    freq = battery.action_frequencies(_FakeResolving(), player_range)

    assert abs(freq['fold'] - 0.25) < 1e-6
    assert abs(freq['call'] - 0.75) < 1e-6
    assert abs(sum(freq.values()) - 1.0) < 1e-6


def test_every_anchor_names_a_real_spot():
    names = {spot['name'] for spot in battery.SPOTS}
    for anchor_name in battery.ANCHORS:
        assert anchor_name in names, f'anchor {anchor_name} has no spot'


def test_every_spot_is_walkable():
    """A step missing its public state would be silently resolved at the
    wrong node, so check the schema rather than trusting the literals."""
    state_keys = {'board', 'bets', 'street', 'num_actions'}
    for spot in battery.SPOTS:
        assert state_keys <= set(spot['decision']), spot['name']
        assert len(spot['hole']) == 4, spot['name']
        for step in spot['line']:
            assert state_keys <= set(step), spot['name']
            assert 'action' in step, spot['name']
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_battery.py -q`
Expected: FAIL with `ImportError: cannot import name 'battery'`.

- [ ] **Step 3: Write `deepstack/eval/battery.py`**

```python
"""A fixed set of spots whose action frequencies are recorded and diffed.

Head-to-head chip results over the hand counts a laptop can play are noise
(the audit measured the same bot swinging from -1900 to +12600 mbb/hand on
identical settings). This battery is the fast half of the acceptance gate: it
cannot prove the bot is strong, but it catches gross regressions in seconds
and pins the specific defects the audit found.

ANCHORS are upper bounds taken from that audit. They are not equilibrium
values — they are "this measurably got worse" tripwires.
"""

import torch

from deepstack import settings
from deepstack.settings import Players, Actions
from deepstack.cards import card_tools

_FLOP = 'Kd8s3h'
_TURN = 'Kd8s3h2c'


def _action_key(action: int) -> str:
    if action == Actions.fold:
        return 'fold'
    if action == Actions.ccall:
        return 'call'
    return f'raise:{int(action)}'


def action_frequencies(resolving, player_range: torch.Tensor) -> dict:
    """Range-weighted probability of each action at the resolved root.

    The per-hand strategy is what the solver returns; weighting it by the
    player's own range is what turns it into "how often does this bot fold
    here", which is the only form comparable across runs.
    """
    strategy = resolving.resolve_results['strategy']
    weights = player_range / player_range.sum().clamp(min=1e-9)
    freq = (strategy * weights.unsqueeze(0)).sum(dim=1)
    return {_action_key(a): float(v)
            for a, v in zip(resolving.get_possible_actions(), freq.tolist())}


# Each spot: the bot's seat, its hole cards, the forced decisions it must be
# walked through first, and the decision to measure. Every step carries its
# own public state because the line crosses streets — continual re-solving
# updates different invariants depending on whether the street changed, so a
# step cannot be described by its action alone.
#
# 'preflop raise to 300' means the bot (BB) raised a limp; the opponent
# calling it is what produces the flop states below.
_PRE_LIMP = {'board': '', 'bets': [100, 100],
             'street': settings.PREFLOP, 'num_actions': 1}
_FLOP_OPEN = {'board': _FLOP, 'bets': [300, 300],
              'street': settings.FLOP, 'num_actions': 0}

SPOTS = [
    {
        'name': 'sb_open',
        'position': Players.P1,
        'hole': 'AsKd',
        'line': [],
        'decision': {'board': '', 'bets': [50, 100],
                     'street': settings.PREFLOP, 'num_actions': 0},
    },
    {
        'name': 'bb_vs_limp',
        'position': Players.P2,
        'hole': 'AsKd',
        'line': [],
        'decision': dict(_PRE_LIMP),
    },
    {
        'name': 'bb_flop_first_to_act',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300)],
        'decision': dict(_FLOP_OPEN),
    },
    {
        # Opponent bets 300 into 600: half pot.
        'name': 'bb_flop_vs_half_pot',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _FLOP, 'bets': [600, 300],
                     'street': settings.FLOP, 'num_actions': 1},
    },
    {
        # Opponent bets 1500 into 600: two and a half pots.
        'name': 'bb_flop_vs_overbet',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _FLOP, 'bets': [1800, 300],
                     'street': settings.FLOP, 'num_actions': 1},
    },
    {
        # Flop checked through, so the turn opens at the same bets.
        'name': 'bb_turn_first_to_act',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _TURN, 'bets': [300, 300],
                     'street': settings.TURN, 'num_actions': 0},
    },
]

# spot name -> (metric key, upper bound). Sources, all from the 2026-08-05
# audit of the pre-fix bot:
#   sb_open fold 8.3 %       — solved HUNL 200bb folds ~0 % from the SB
#   half-pot fold 37.7 %     — pure-bluff indifference is 300/900 = 33.3 %
#   overbet fold 75.0 %      — pure-bluff indifference is 1500/2100 = 71.4 %
ANCHORS = {
    'sb_open': ('fold', 0.010),
    'bb_flop_vs_half_pot': ('fold', 0.340),
    'bb_flop_vs_overbet': ('fold', 0.720),
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_battery.py -q`
Expected: 3 passed.

- [ ] **Step 5: Write `scripts/run_battery.py`**

```python
#!/usr/bin/env python3
"""Measure the bot on the fixed battery; write or diff a JSON baseline.

    PYTHONPATH=. venv/bin/python scripts/run_battery.py --out baseline.json
    PYTHONPATH=. venv/bin/python scripts/run_battery.py --compare baseline.json

Walks a fresh ContinualResolving through each spot's forced line so the
per-hand invariants (player range, opponent CFV bound) are the ones real play
would produce, then records the range-weighted action frequencies at the
measured decision.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.eval import battery
from deepstack.play.player import DeepStackPlayer


def _forced(resolver, node, action):
    """Resolve, then apply a chosen action, keeping the invariants intact."""
    node.board = card_tools.canonicalize_board(node.board)
    resolver._resolve_node(node)
    resolver.current_opponent_cfvs_bound = resolver.resolving.get_action_cfv(action)
    resolver.current_opponent_range_estimate = resolver.resolving.get_opponent_range()
    strategy = resolver.resolving.get_action_strategy(action)
    resolver.current_player_range = resolver.current_player_range * strategy
    total = resolver.current_player_range.sum()
    if total > 1e-9:
        resolver.current_player_range /= total
    resolver.decision_id += 1
    resolver.last_action = action
    resolver.last_node = node


def _node(bot, spot, step):
    board = [card_tools.string_to_card(step['board'][i:i + 2])
             for i in range(0, len(step['board']), 2)]
    return bot._build_node(
        board=board,
        bets=step['bets'],
        street=step['street'],
        current_player=spot['position'],
        num_actions_this_round=step['num_actions'])


def _measure(bot, spot):
    hole = [card_tools.string_to_card(spot['hole'][i:i + 2])
            for i in (0, 2)]
    bot.start_new_hand(spot['position'], hole)
    resolver = bot.resolver

    # Each forced step carries its own public state, so a line that crosses
    # streets updates the same invariants real play would.
    for step in spot['line']:
        _forced(resolver, _node(bot, spot, step), step['action'])

    node = _node(bot, spot, spot['decision'])
    node.board = card_tools.canonicalize_board(node.board)
    resolver._resolve_node(node)
    return battery.action_frequencies(resolver.resolving,
                                      resolver.current_player_range)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', help='Write results here as JSON.')
    p.add_argument('--compare', help='Diff against a previous JSON file.')
    args = p.parse_args()

    bot = DeepStackPlayer(load_models=True)
    results = {}
    for spot in battery.SPOTS:
        t0 = time.time()
        results[spot['name']] = _measure(bot, spot)
        print(f"{spot['name']:<26} [{time.time() - t0:5.1f}s] "
              + '  '.join(f'{k}={v:.3f}'
                          for k, v in results[spot['name']].items()))

    violations = []
    for name, (key, bound) in battery.ANCHORS.items():
        value = results.get(name, {}).get(key)
        if value is not None and value > bound:
            violations.append(f'  {name}.{key} = {value:.3f} > {bound:.3f}')

    if args.compare:
        with open(args.compare) as handle:
            before = json.load(handle)
        print('\n--- diff vs baseline ---')
        for name, after in results.items():
            for key, value in after.items():
                old = before.get(name, {}).get(key)
                if old is None:
                    print(f'  {name}.{key}: (new) {value:.3f}')
                elif abs(value - old) >= 0.02:
                    print(f'  {name}.{key}: {old:.3f} -> {value:.3f} '
                          f'({value - old:+.3f})')

    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(results, handle, indent=2, sort_keys=True)
        print(f'\nwrote {args.out}')

    if violations:
        print('\nANCHOR VIOLATIONS:')
        print('\n'.join(violations))
        raise SystemExit(1)
    print('\nall anchors satisfied')


if __name__ == '__main__':
    main()
```

- [ ] **Step 6: Record the pre-fix baseline**

Run: `PYTHONPATH=. venv/bin/python scripts/run_battery.py --out data/turn_work/battery_baseline.json`
Expected: six lines of frequencies. It will **exit 1 on anchor violations** — that is correct today: `sb_open.fold` was measured at 0.083 against a 0.010 bound. Record the numbers; the file is the baseline every later change is diffed against.

- [ ] **Step 7: Commit**

```bash
git add deepstack/eval/battery.py scripts/run_battery.py tests/test_battery.py data/turn_work/battery_baseline.json
git commit -m "feat(eval): add fixed strategy battery with audit-derived anchors"
```

---

### Task 9: Stream raw samples during training

At k=1000 the bucketized tensors for 2.1M turn samples are 46.9 GiB; at k=4000 they are 187.8 GiB and at k=8000, 375.5 GiB. Pre-materializing is what caps the bucket count today. Bucketizing per mini-batch removes the cap and makes changing k a flag.

**Files:**
- Create: `deepstack/training/raw_dataset.py`
- Modify: `deepstack/training/train.py` (add `use_raw` parameter; branch the data source)
- Test: `tests/test_raw_dataset.py`

**Interfaces:**
- Consumes: `data_generation.iter_raw_batches`, `BucketConversion`, `card_tools.board_to_key`.
- Produces: `deepstack.training.raw_dataset.RawBucketDataset(prefix, bucket_count, device)` with
  - `.__len__() -> int` (number of samples),
  - `.batch(indices: torch.Tensor) -> (inputs, targets, mask)` shaped `(n, 2k+1)`, `(n, 2k)`, `(n, 2k)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_raw_dataset.py`:

```python
"""Streaming bucketization must equal the pre-materialized path exactly."""

import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.datagen.data_generation import _bucketize_one_file
from deepstack.training.raw_dataset import RawBucketDataset


def _write_raw(directory, n=4):
    board = card_tools.canonicalize_board(
        card_tools.string_to_board('Kd8s3h2c'))
    hc = card_tools.HAND_COUNT
    torch.manual_seed(0)
    payload = {
        'board': board.unsqueeze(0).repeat(n, 1).cpu(),
        'p1_range': torch.rand(n, hc),
        'p2_range': torch.rand(n, hc),
        'p1_cfv': torch.randn(n, hc) * 100.0,
        'p2_cfv': torch.randn(n, hc) * 100.0,
        'pot': torch.tensor([300.0, 600.0, 2000.0, 6000.0][:n]),
    }
    path = os.path.join(directory, 'turn_train_000.raw.pt')
    torch.save(payload, path)
    return os.path.join(directory, 'turn_train')


def test_matches_pre_materialized_bucketization():
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory)
        _bucketize_one_file(prefix + '_000.raw.pt',
                            settings.bucket_count, force=True, verbose=False)
        want_in = torch.load(prefix + '_000.inputs.pt', weights_only=True)
        want_tgt = torch.load(prefix + '_000.targets.pt', weights_only=True)
        want_mask = torch.load(prefix + '_000.mask.pt', weights_only=True)

        dataset = RawBucketDataset(prefix, settings.bucket_count,
                                   torch.device('cpu'))
        got_in, got_tgt, got_mask = dataset.batch(torch.arange(len(dataset)))

        assert len(dataset) == want_in.shape[0]
        assert torch.allclose(got_in, want_in, atol=1e-5)
        assert torch.allclose(got_tgt, want_tgt, atol=1e-5)
        assert torch.allclose(got_mask, want_mask, atol=1e-5)


def test_shapes_follow_the_bucket_count():
    with tempfile.TemporaryDirectory() as directory:
        prefix = _write_raw(directory, n=2)
        k = 137
        dataset = RawBucketDataset(prefix, k, torch.device('cpu'))
        inputs, targets, mask = dataset.batch(torch.tensor([0, 1]))

        assert inputs.shape == (2, 2 * k + 1)
        assert targets.shape == (2, 2 * k)
        assert mask.shape == (2, 2 * k)
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_raw_dataset.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'deepstack.training.raw_dataset'`.

- [ ] **Step 3: Write `deepstack/training/raw_dataset.py`**

```python
"""Bucketize raw samples per mini-batch instead of once onto disk.

Pre-materializing the bucketized tensors costs 46.9 GiB for 2.1M turn samples
at 1000 buckets, 187.8 GiB at 4000 and 375.5 GiB at 8000 — which is the real
reason the bucket count has never been raised. Projecting inside the training
loop is cheap (one scatter_add per sample, with the per-board conversion
matrices cached) and makes the bucket count a flag.

Produces byte-comparable output to data_generation._bucketize_one_file; the
test asserts that equality, because any drift silently changes what the
network is trained on.
"""

import glob

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets.bucket_conversion import BucketConversion


class RawBucketDataset:
    """Lazy view over ``{prefix}_*.raw.pt`` that yields trainable batches."""

    def __init__(self, prefix: str, bucket_count: int, device: torch.device):
        self.bucket_count = int(bucket_count)
        self.device = device
        self._files = sorted(glob.glob(prefix + '_*.raw.pt'))
        if not self._files:
            raise FileNotFoundError(f'No raw samples at {prefix}_*.raw.pt')

        # (file index, row index) per global sample index. Only the counts are
        # read up front — sample payloads stay on disk until asked for.
        self._index = []
        for file_idx, path in enumerate(self._files):
            payload = torch.load(path, weights_only=True)
            self._index.extend(
                (file_idx, row) for row in range(int(payload['pot'].shape[0])))
        self._cached_file_idx = None
        self._cached_payload = None
        self._convs = {}

    def __len__(self) -> int:
        return len(self._index)

    def _payload(self, file_idx: int):
        if self._cached_file_idx != file_idx:
            self._cached_payload = torch.load(self._files[file_idx],
                                              weights_only=True)
            self._cached_file_idx = file_idx
        return self._cached_payload

    def _conv(self, board: torch.Tensor) -> BucketConversion:
        key = card_tools.board_to_key(board)
        conv = self._convs.get(key)
        if conv is None:
            conv = BucketConversion(bucket_count=self.bucket_count)
            conv.set_board(board)
            self._convs[key] = conv
        return conv

    def batch(self, indices: torch.Tensor):
        """-> (inputs, targets, mask) for the given global sample indices."""
        k = self.bucket_count
        n = int(indices.numel())
        inputs = torch.zeros(n, 2 * k + 1, dtype=settings.dtype,
                             device=self.device)
        targets = torch.zeros(n, 2 * k, dtype=settings.dtype,
                              device=self.device)
        mask = torch.zeros(n, 2 * k, dtype=settings.dtype, device=self.device)

        # Sorting keeps consecutive samples inside one file, so the payload
        # cache actually hits instead of thrashing on a shuffled epoch.
        order = sorted(range(n), key=lambda i: self._index[int(indices[i])])
        for out_row in order:
            file_idx, row = self._index[int(indices[out_row])]
            payload = self._payload(file_idx)

            board = payload['board'][row].to(torch.long)
            conv = self._conv(board)
            pot = max(float(payload['pot'][row]), 1.0)

            for player, (range_key, cfv_key) in enumerate(
                    (('p1_range', 'p1_cfv'), ('p2_range', 'p2_cfv'))):
                card_range = payload[range_key][row].to(
                    settings.device, settings.dtype)
                card_cfv = payload[cfv_key][row].to(
                    settings.device, settings.dtype)
                lo, hi = player * k, (player + 1) * k
                inputs[out_row, lo:hi] = conv.card_range_to_bucket_range(
                    card_range).to(self.device)
                targets[out_row, lo:hi] = conv.card_value_to_bucket_value(
                    card_cfv / pot, card_range).to(self.device)

            inputs[out_row, -1] = pot / settings.stack
            mask[out_row] = conv.get_possible_bucket_mask().repeat(
                settings.player_count).to(self.device)

        return inputs, targets, mask
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/test_raw_dataset.py -q`
Expected: 2 passed.

- [ ] **Step 5: Wire it into `deepstack/training/train.py`**

Add `use_raw: bool = False` to the `train()` signature (after `tag`). Immediately after the existing `load_data(...)` call (around line 145), branch:

```python
    if use_raw:
        from deepstack.training.raw_dataset import RawBucketDataset
        train_source = RawBucketDataset(
            os.path.join(data_dir, f'{street_name}_train'), bc, device)
        valid_source = RawBucketDataset(
            os.path.join(data_dir, f'{street_name}_valid'), bc, device)
        print(f'Streaming raw samples: {len(train_source)} train, '
              f'{len(valid_source)} valid (bucketized per mini-batch)')
    else:
        train_source = valid_source = None
```

Then in the epoch loop replace the three slicing lines (currently lines 208-211) with:

```python
            if train_source is not None:
                batch_in, batch_tgt, batch_mask = train_source.batch(idx)
            else:
                batch_in = train_inputs[idx].to(device, non_blocking=True)
                batch_tgt = train_targets[idx].to(device, non_blocking=True)
                batch_mask = train_masks[idx].to(device, non_blocking=True)
```

and the validation slice (lines 232-235) with:

```python
                    span = torch.arange(start, end)
                    if valid_source is not None:
                        batch_in, batch_tgt, batch_mask = valid_source.batch(span)
                    else:
                        batch_in = valid_inputs[start:end].to(device, non_blocking=True)
                        batch_tgt = valid_targets[start:end].to(device, non_blocking=True)
                        batch_mask = valid_masks[start:end].to(device, non_blocking=True)
```

Guard the sample counts so `perm` and the validation range use the streaming lengths:

```python
    n_train = (len(train_source) if train_source is not None
               else train_inputs.shape[0])
    n_valid = (len(valid_source) if valid_source is not None
               else (valid_inputs.shape[0] if valid_data is not None else 0))
```

and use `n_train` / `n_valid` in place of `train_inputs.shape[0]` / `valid_inputs.shape[0]` in the two loop bounds and in `torch.randperm`.

When `use_raw` is true, `load_data` must not be called at all — it would try to read the bucketized tensors that no longer exist. Guard it:

```python
    if use_raw:
        train_inputs = train_targets = train_masks = None
        valid_data = None
    else:
        (train_inputs, train_targets, train_masks), valid_data = load_data(
            data_dir, street_name, torch.device('cpu'), require_valid=validate)
```

Skip the `data_fits` / `.to(device)` block entirely when `use_raw` is true.

- [ ] **Step 6: Add the `--raw` flag to the turn training entry point**

In `scripts/train_turn_network.py`, add:

```python
    p.add_argument('--raw', action='store_true',
                   help='Bucketize raw samples per mini-batch instead of '
                        'reading pre-materialized tensors. Required above '
                        '1000 buckets — the materialized form is 188 GiB at '
                        'k=4000.')
```

and pass `use_raw=args.raw` into `train(...)`.

- [ ] **Step 7: Verify the streaming path trains**

Run: `PYTHONPATH=. venv/bin/python scripts/train_turn_network.py --raw --epochs 2 --tag rawsmoke 2>&1 | tail -8`
Expected: two epoch lines with finite train and valid losses, and `data/models/turn_rawsmoke_training_log.csv` written. If no raws are restored yet, expected instead is the `FileNotFoundError: No raw samples at ...` from `RawBucketDataset` — a clear message, not a traceback in the loop.

- [ ] **Step 8: Verify the non-streaming path is unchanged**

Run: `PYTHONPATH=. venv/bin/python -m pytest tests/ -q 2>&1 | tail -5`
Expected: same failure count as Task 1.

- [ ] **Step 9: Commit**

```bash
git add deepstack/training/raw_dataset.py deepstack/training/train.py scripts/train_turn_network.py tests/test_raw_dataset.py
git commit -m "feat(training): bucketize raw samples per mini-batch to lift the k ceiling"
```

---

## After this plan

The gate for retraining the turn network (spec step 5): the winning scheme from Task 7 must have a lower floor MAE than `baseline` without a material drop in cross-board consistency, the resulting validation loss must not be worse than 0.0383, and `scripts/run_battery.py --compare` must show no anchor regressing.

## Scheme decision: `rank1000`, and the bucket count stays at 1000

Settled by measurement during Task 6, before the bench ran. Across three
independent board panels:

| scheme | consistency | pairs comparable | buckets per board |
|---|---|---|---|
| current global | 0.9989 / 0.9995 / 0.9989 | 10/66, 7/45, 40/66 | 46-98 |
| **`rank1000`** | **0.9888 / 0.9865 / 0.9920** | **all** | **1000** |
| `balanced1000` | 0.9572 / 0.9652 / 0.9663 | all | 1000 |

`rank1000` wins and, importantly, wins **without changing the bucket count**.
The network input stays 2x1000+1 and the output 2x1000, so the architecture,
the paper's 1000-cluster specification, and every trained checkpoint shape are
untouched. It also drops a pipeline step: `rank_buckets` ranks hands within
their own board by strength and needs no k-means centroids at all.

Raising k to 4000-8000 was the alternative route to the same goal and is no
longer needed. The `kNNNN` schemes remain available in the bench as a
comparison, not as a plan. This also removes the original justification for
Task 9's streaming dataset — the 188 GiB materialization wall only existed at
k=4000. Task 9 still earns its place for a smaller reason: it makes swapping
bucketing schemes free, where today each experiment costs a full
re-materialization of 46.9 GiB over 2.1M samples, and it avoids holding
41.6 + 46.9 GiB on disk at once.

`balanced1000` is retained only as a documented negative result: it fills
every bucket but places just 2.8-8.8% of hands on their nearest centroid,
losing the centroid meaning it was supposed to preserve.

**Both post-flop streets carry the same defect, and both must be re-bucketized.**
Measured directly via the network's own input vector (non-zero slots of the
bucket-range the value net receives, with `BucketConversion`'s cache cleared
between schemes):

| street | slots used of 1000 | max hands in one bucket | after `rank1000` |
|---|---|---|---|
| flop | 81, 100, 101, 81 | up to 65 | 1000, max 2 |
| turn | 33, 55, 65, 65 | up to 84 | 1000, max 2 |
| preflop (169 types) | 169 of 169 | 12 | already healthy, do not touch |

The pre-flop auxiliary representation is fine by construction — 169 fixed hand
types, all populated, and 12 is simply the combination count of an offsuit
hand. Only flop and turn use the global k-means that fragments.

The dependency runs turn buckets → turn network → flop play, and flop buckets
→ flop network → pre-flop play, so the two fixes improve different streets.
Turn is the expensive half and needs no new CFR at all (its 2.1M raw samples
re-project in hours). Flop data is being regenerated anyway — the new turn
network makes the old flop targets stale — so its re-bucketization rides along
with that run at almost no extra cost, and flop is the weakest of the three
networks today (0.098 against the paper's 0.034).

Two follow-on cycles, each needing its own spec:

1. **LBR.** Deferred deliberately: probing "how often does the bot fold to a bet of size s" requires querying hypothetical branches of a *stateful* continual re-solver, and how to clone the resolver for that is a design decision, not an implementation detail.
2. **Flop and aux regeneration.** Only after the new turn network passes its gate, otherwise the flop data would be generated twice.
