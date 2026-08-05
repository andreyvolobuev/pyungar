#!/usr/bin/env python3
"""Chance-action CFV lookups for continual re-solving (update rule (ii)).

Covers the two street-closing shapes on a full (turn) tree:
  case 1 — OUR action closes the street (call of a bet): the action child is
           the chance node itself;
  case 2 — the OPPONENT's check/call closes it (we check / we bet): the
           chance node is one level deeper, reached through their closing
           action. The lookup must descend and return card-specific values.

Verified properties:
  - values are conditioned on the dealt card (differ across river cards);
  - python and native backends agree (same tree, low iteration count);
  - values are per-unit-reach (dividing by the action/board weight), the
    same convention as get_results' children_cfvs and the NN path.

Usage:
    cd deepstack_nlhe
    python tests/test_chance_action_cfv.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players, Actions
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node

ITERS, SKIP = 100, 50

# Pristine defaults are captured by conftest.py via _cfr_settings_snapshot,
# before any test module is imported. We import them here to restore in teardown.
from tests._cfr_settings_snapshot import PRISTINE_CFR_ITERS, PRISTINE_CFR_SKIP_ITERS


def _apply_lowered_iters():
    """Apply lowered iteration counts for this module's performance optimization.

    Called from setup_module (pytest) and __main__ (direct run).
    NOT called at import time, to keep collection phase clean.
    """
    settings.cfr_iters[settings.TURN] = ITERS
    settings.cfr_skip_iters[settings.TURN] = SKIP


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
    collected afterwards). Asserting the LOWERED values are in effect makes it
    fail if setup_module ever stops running too — a silent 20x slowdown here
    and, worse, no evidence that the teardown it guards is being reached.
    """
    assert settings.cfr_iters[settings.TURN] == ITERS
    assert settings.cfr_skip_iters[settings.TURN] == SKIP


def check(name, ok, extra=''):
    RESULTS.append(ok)
    print(('  PASS ' if ok else '  FAIL ') + name + ('  ' + extra if extra else ''))
    return ok


def make_resolving(node, use_native):
    board = node.board
    p1 = card_tools.get_uniform_range(board)
    p2 = card_tools.get_random_range(board, torch.Generator().manual_seed(5))
    r = Resolving(force_hand_level=True, use_native=use_native)
    r.resolve_first_node(node, p1, p2, nn_value=None)
    return r


def turn_node_street_start(pot):
    n = Node()
    n.board = card_tools.string_to_board('Ts6d8h2c')
    n.street = settings.TURN
    n.current_player = Players.P2
    n.bets = [pot, pot]
    n.num_actions_this_round = 0
    return n


def turn_node_facing_bet():
    n = Node()
    n.board = card_tools.string_to_board('Ts6d8h2c')
    n.street = settings.TURN
    n.current_player = Players.P2
    n.bets = [6000, 2000]  # P1 bet to 6000, P2 to act with 2000 committed
    n.num_actions_this_round = 1
    n.last_full_raise_size = 4000.0
    return n


def rivers(board):
    used = set(board.tolist())
    return [c for c in range(settings.card_count) if c not in used][:3]


def river_board(board, card):
    return card_tools.canonicalize_board(
        torch.tensor(board.tolist() + [card], dtype=torch.long))


def run_case(name, node, action_pick):
    res_py = make_resolving(node, use_native=False)
    res_nat = make_resolving(node, use_native=True)
    actions = res_py.get_possible_actions()
    action = action_pick(actions)
    board = node.board

    vals = []
    worst_backend = 0.0
    for rc in rivers(board):
        rb = river_board(board, rc)
        v_py = res_py.get_chance_action_cfv(action, rb)
        v_nat = res_nat.get_chance_action_cfv(action, rb)
        worst_backend = max(worst_backend,
                            float((v_py - v_nat).abs().max()))
        vals.append(v_py)
    pot = float(min(node.bets))
    check(f'{name}: card-specific values',
          float((vals[0] - vals[1]).abs().max()) > 1e-6,
          f'|v(r1)-v(r2)|max={float((vals[0]-vals[1]).abs().max()):.3f}')
    # Backend trajectories diverge chaotically in float32 (verified ~0 at
    # 10 iterations); require agreement within 0.5% of the pot at 100.
    check(f'{name}: python == native', worst_backend < 0.005 * pot,
          f'max|d|={worst_backend:.4f} chips ({worst_backend/pot*100:.3f}% of pot)')
    scale = max(float(v.abs().max()) for v in vals)
    check(f'{name}: per-unit scale sane', 0.0 < scale < 3 * settings.stack,
          f'max|v|={scale:.0f} chips')


if __name__ == '__main__':
    _apply_lowered_iters()
    # case 1: we CALL a bet -> chance node directly after our action
    run_case('case1 call-closes', turn_node_facing_bet(),
             lambda acts: Actions.ccall)
    # case 2: we CHECK, opponent checks behind -> chance one level deeper
    run_case('case2 check-check', turn_node_street_start(2000),
             lambda acts: Actions.ccall)
    # case 2: we BET, opponent calls -> chance one level deeper
    run_case('case2 bet-call', turn_node_street_start(2000),
             lambda acts: next(a for a in acts if a > 0))

    n_pass = sum(RESULTS)
    print(f'\n{n_pass}/{len(RESULTS)} checks passed')
    sys.exit(0 if n_pass == len(RESULTS) else 1)
