#!/usr/bin/env python3
"""Lookahead action sets must match DeepStack Supplement Table S3.

Table S3 (F, C always available; A always appended by bet_sizing),
verified against the PDF text layer — per-row token counts (flop=13,
pre-flop=15, river=16) make the column split unambiguous:
    Round     First action      Second action         Remaining
    Pre-flop  F, C, 1/2P, P, A  F, C, 1/2P, P, 2P, A  F, C, P, A
    Flop      F, C, 1/2P, P, A  F, C, P, A            F, C, P, A
    Turn      F, C, 1/2P, P, A  F, C, P, A            F, C, P, A
    River     F, C, 1/2P, P, 2P, A  F, C, 1/2P, P, 2P, A  F, C, P, A

Usage:
    cd deepstack_nlhe
    python tests/test_table_s3_actions.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings


def test_first_action_fractions():
    expected = {
        settings.PREFLOP: [0.5, 1.0],
        settings.FLOP: [0.5, 1.0],
        settings.TURN: [0.5, 1.0],
        settings.RIVER: [0.5, 1.0, 2.0],
    }
    assert settings.bet_sizing_first_action == expected, (
        f'first-action bet fractions diverge from Table S3: '
        f'{settings.bet_sizing_first_action}')
    print('PASS first-action fractions match Table S3')


def test_second_action_fractions():
    expected = {
        settings.PREFLOP: [0.5, 1.0, 2.0],
        settings.FLOP: [1.0],
        settings.TURN: [1.0],
        settings.RIVER: [0.5, 1.0, 2.0],
    }
    assert settings.bet_sizing_second_action == expected, (
        f'second-action bet fractions diverge from Table S3 '
        f'(preflop second action is F, C, 1/2P, P, 2P, A — pot-sized bet '
        f'included): {settings.bet_sizing_second_action}')
    print('PASS second-action fractions match Table S3')


def test_remaining_actions_and_iterations():
    assert settings.bet_sizing_default == [1.0]
    assert settings.cfr_iters == {settings.PREFLOP: 1000, settings.FLOP: 1000,
                                  settings.TURN: 1000, settings.RIVER: 2000}
    assert settings.cfr_skip_iters == {settings.PREFLOP: 980,
                                       settings.FLOP: 500,
                                       settings.TURN: 500,
                                       settings.RIVER: 1000}
    print('PASS remaining actions and CFR iteration counts match Table S3')


def main():
    test_first_action_fractions()
    test_second_action_fractions()
    test_remaining_actions_and_iterations()
    print('ALL PASS')


if __name__ == '__main__':
    main()
