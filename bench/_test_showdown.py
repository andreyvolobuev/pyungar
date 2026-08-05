#!/usr/bin/env python3
"""TDD: sort-based river showdown must equal the matmul  r @ equity_matrix,
exactly in real arithmetic (float64 -> ~1e-12). Tested over many river boards
+ edge cases (paired, monotone, straight, quads, full house)."""
import os, sys
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from deepstack.cards import card_tools as ct
from deepstack.solver import terminal_equity
from deepstack.cards import evaluator

HC = ct.HAND_COUNT
HAND_CARDS = ct.get_hand_cards_tensor().numpy().astype(np.int64)  # (HC,2) cards per hand


def sort_showdown(r, ranks):
    """O(HC log HC) equivalent of r @ river_equity_matrix.
    r: (HC,) opponent range (0 on invalid hands). ranks: treys rank, 0=invalid.
    c[k] = sum_{opp i, noncollide, valid} r[i]*sign,  sign=+1 if k beats i
    (ranks[i] > ranks[k]), -1 if loses, 0 tie."""
    valid = ranks > 0
    # --- global ranked prefix/suffix sums over valid opponents ---
    vidx = np.where(valid)[0]
    sr = ranks[vidx]
    o = np.argsort(sr, kind='stable')
    sr = sr[o]
    csum = np.concatenate([[0.0], np.cumsum(r[vidx][o])])  # csum[m] = sum of first m
    total = csum[-1]
    nless = np.searchsorted(sr, ranks, side='left')   # #valid opp ranked better (rank < k)
    nle = np.searchsorted(sr, ranks, side='right')    # #valid opp ranked <= k
    better = csum[nless]                              # opp that BEAT k
    worse = total - csum[nle]                         # opp k BEATS
    c = worse - better                                # before card removal

    # --- per-card ranked sums (for blocking) ---
    card_arr = [None] * 52
    for card in range(52):
        idx = np.where(((HAND_CARDS[:, 0] == card) | (HAND_CARDS[:, 1] == card)) & valid)[0]
        if len(idx) == 0:
            card_arr[card] = (np.empty(0), np.array([0.0]))
            continue
        rr = ranks[idx]
        oc = np.argsort(rr, kind='stable')
        card_arr[card] = (rr[oc], np.concatenate([[0.0], np.cumsum(r[idx][oc])]))

    # subtract card-sharing opponents: blocked[k] = sum over k's 2 cards of (worse_c - better_c)
    for k in vidx:
        rk = ranks[k]
        for card in (HAND_CARDS[k, 0], HAND_CARDS[k, 1]):
            s, sc = card_arr[card]
            b_c = sc[np.searchsorted(s, rk, side='left')]
            w_c = sc[-1] - sc[np.searchsorted(s, rk, side='right')]
            c[k] -= (w_c - b_c)
    return c * valid


def matmul_ref(r, board):
    te = terminal_equity.TerminalEquity()
    te.set_board(board)
    M = te.equity_matrix.cpu().numpy().astype(np.float64)
    return r @ M


def check(board, rng):
    ranks = evaluator.batch_eval(board).cpu().numpy().astype(np.float64)  # 0 = invalid
    valid = (ranks > 0).astype(np.float64)
    r = rng.random(HC) * valid
    s = r.sum()
    if s > 0:
        r = r / s
    expected = matmul_ref(r, board)
    got = sort_showdown(r, ranks)
    return float(np.abs(expected - got).max())


rng = np.random.default_rng(0)
boards = []
for _ in range(1000):
    cards = sorted(rng.choice(52, size=5, replace=False).tolist())
    boards.append(ct.canonicalize_board(torch.tensor(cards, dtype=torch.long)))
for s in ["As Ks Qs Js Ts", "2s 2h 2d 2c 5s", "2s 3s 4s 5s 6s",
          "Ah Ad Kh Kd Qs", "7s 7h 7d Kc Ks", "2c 5d 9h Js Ad"]:
    boards.append(ct.string_to_board(s))

maxerr = 0.0
for b in boards:
    maxerr = max(maxerr, check(b, rng))
print(f"river boards tested: {len(boards)}   max_err = {maxerr:.3e}")
print("OK" if maxerr < 1e-9 else "FAIL")
sys.exit(0 if maxerr < 1e-9 else 1)
