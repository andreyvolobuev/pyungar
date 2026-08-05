#!/usr/bin/env python3
"""Gadget re-solving must work from BOTH seats.

lookahead ranges are indexed by player id (0 = P1/SB, 1 = P2/BB), not by
acting role. resolve() used to copy the re-solving player's range into
ranges[0] unconditionally; whenever the bot re-solved as P2 (every BB
postflop decision), its own range slot stayed zero and the CFR-D gadget
overwrote slot 0, silently producing garbage strategies. Regression: after
resolve(), the acting slot holds the (normalized) player range, the gadget
populates the opponent slot, and the opponent's achieved CFVs are non-zero
— for both seats and both backends.

Usage:
    cd deepstack_nlhe
    python tests/test_resolve_position.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node
# Lowered for speed — this module only checks position bookkeeping, not
# convergence. pytest imports every test module into ONE process, so the
# override must be undone in teardown_module or it poisons every module
# collected afterwards (that is what broke test_table_s3_actions).
# Pristine defaults are captured by conftest.py via _cfr_settings_snapshot,
# before any test module is imported. We import them here to restore in teardown.
from tests._cfr_settings_snapshot import PRISTINE_CFR_ITERS, PRISTINE_CFR_SKIP_ITERS


_LOWERED_ITERS, _LOWERED_SKIP = 50, 25


def _apply_lowered_iters():
    """Apply lowered iteration counts for this module's performance optimization.

    Called from setup_module (pytest) and __main__ (direct run).
    NOT called at import time, to keep collection phase clean.
    """
    settings.cfr_iters[settings.TURN] = _LOWERED_ITERS
    settings.cfr_skip_iters[settings.TURN] = _LOWERED_SKIP


def setup_module(_module):
    # Apply lowered values before pytest tests run.
    _apply_lowered_iters()


def teardown_module(_module):
    # Restore to pristine defaults captured before any test module was imported.
    settings.cfr_iters.clear()
    settings.cfr_iters.update(PRISTINE_CFR_ITERS)
    settings.cfr_skip_iters.clear()
    settings.cfr_skip_iters.update(PRISTINE_CFR_SKIP_ITERS)

RESULTS = []


def test_settings_restored():
    """Ensure pytest runs setup/teardown_module for this file.

    Its real job is to exist so teardown_module fires and restores the CFR
    settings this module lowers (otherwise the override poisons every module
    collected afterwards, which is what broke test_table_s3_actions).
    Asserting the LOWERED values are in effect makes it fail if setup_module
    ever stops running too, instead of passing vacuously.
    """
    assert settings.cfr_iters[settings.TURN] == _LOWERED_ITERS
    assert settings.cfr_skip_iters[settings.TURN] == _LOWERED_SKIP


def check(name, ok, extra=''):
    RESULTS.append(ok)
    print(('  PASS ' if ok else '  FAIL ') + name + ('  ' + extra if extra else ''))


def probe(position, use_native):
    node = Node()
    node.board = card_tools.string_to_board('Ts6d8h2c')
    node.street = settings.TURN
    node.current_player = position
    node.bets = [2000, 2000]
    node.num_actions_this_round = 1 if position == Players.P1 else 0

    our_range = card_tools.get_uniform_range(node.board)
    bound = torch.full((card_tools.HAND_COUNT,), 50.0, dtype=settings.dtype,
                       device=settings.device)

    r = Resolving(force_hand_level=True, use_native=use_native)
    res = r.resolve(node, our_range, bound)

    acting = position - 1
    tag = f'P{position} native={use_native}'
    tree = r.lookahead.tree
    check(f'{tag}: acting slot holds player range',
          abs(float(tree.ranges[acting].sum()) - 1.0) < 1e-4,
          f'sum={float(tree.ranges[acting].sum()):.4f}')
    check(f'{tag}: gadget populated opponent slot',
          float(tree.ranges[1 - acting].sum()) > 1.0,
          f'sum={float(tree.ranges[1 - acting].sum()):.1f}')
    check(f'{tag}: opponent CFVs non-zero',
          float(res['achieved_cfvs'].abs().max()) > 1.0,
          f'max={float(res["achieved_cfvs"].abs().max()):.1f}')


if __name__ == '__main__':
    _apply_lowered_iters()
    for use_native in (False, True):
        probe(Players.P1, use_native)
        probe(Players.P2, use_native)
    n_pass = sum(RESULTS)
    print(f'\n{n_pass}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_pass == len(RESULTS) else 1)
