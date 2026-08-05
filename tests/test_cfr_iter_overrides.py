#!/usr/bin/env python3
"""--cfr-iters override semantics: defaults stay Table S3; overrides accept a
plain number (all streets) or street=N pairs; the omitted-iteration count
keeps each street's Table S3 ratio (pre-flop 98%, others 50%).

Usage:
    cd deepstack_nlhe
    python tests/test_cfr_iter_overrides.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack import settings

DEFAULT_ITERS = copy.deepcopy(settings.cfr_iters)
DEFAULT_SKIPS = copy.deepcopy(settings.cfr_skip_iters)


def reset():
    settings.cfr_iters.update(DEFAULT_ITERS)
    settings.cfr_skip_iters.update(DEFAULT_SKIPS)


def test_defaults_table_s3():
    assert settings.cfr_iters == {settings.PREFLOP: 1000, settings.FLOP: 1000,
                                  settings.TURN: 1000, settings.RIVER: 2000}
    assert settings.cfr_skip_iters == {settings.PREFLOP: 980, settings.FLOP: 500,
                                       settings.TURN: 500, settings.RIVER: 1000}
    print('PASS defaults are Table S3')


def test_noop():
    reset()
    settings.apply_cfr_iter_overrides(None)
    settings.apply_cfr_iter_overrides('')
    assert settings.cfr_iters == DEFAULT_ITERS
    print('PASS None/empty spec is a no-op')


def test_per_street():
    reset()
    settings.apply_cfr_iter_overrides('turn=500')
    assert settings.cfr_iters[settings.TURN] == 500
    assert settings.cfr_skip_iters[settings.TURN] == 250     # 50% ratio kept
    assert settings.cfr_iters[settings.RIVER] == 2000        # untouched
    print('PASS turn=500 -> iters 500 / skip 250, others untouched')


def test_all_streets_and_ratio():
    reset()
    settings.apply_cfr_iter_overrides('800')
    assert all(v == 800 for v in settings.cfr_iters.values())
    assert settings.cfr_skip_iters[settings.PREFLOP] == 784  # 98% ratio kept
    assert settings.cfr_skip_iters[settings.TURN] == 400
    print('PASS "800" -> all streets, ratios kept (preflop 98%)')


def test_combo_and_int():
    reset()
    settings.apply_cfr_iter_overrides('turn=500,river=1500')
    assert settings.cfr_iters[settings.TURN] == 500
    assert settings.cfr_iters[settings.RIVER] == 1500
    assert settings.cfr_skip_iters[settings.RIVER] == 750
    reset()
    settings.apply_cfr_iter_overrides(600)
    assert all(v == 600 for v in settings.cfr_iters.values())
    print('PASS comma list and plain int forms')


def test_bad_input():
    reset()
    for bad in ('ocean=5', 'turn=0'):
        try:
            settings.apply_cfr_iter_overrides(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'{bad!r} should raise ValueError')
    print('PASS bad street / non-positive count rejected')


if __name__ == '__main__':
    test_defaults_table_s3()
    test_noop()
    test_per_street()
    test_all_streets_and_ratio()
    test_combo_and_int()
    test_bad_input()
    reset()
    print('ALL PASS')
