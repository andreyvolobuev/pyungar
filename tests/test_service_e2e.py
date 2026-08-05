"""End-to-end: real HTTP stack, concurrent tables, GameState as oracle (M7)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from scripts.verify_bot_service import run_verification


def test_two_tables_random_engine():
    stats = run_verification(engine='random', tables=2, hands=4, seed=17)
    assert stats['hands_played'] == 8
    assert stats['bot_decisions'] > 0
    assert stats['duplicate_retries_checked'] > 0
    assert stats['errors'] == []


def test_four_tables_interleave():
    stats = run_verification(engine='random', tables=4, hands=6, seed=23)
    assert stats['hands_played'] == 24
    assert stats['errors'] == []
    assert stats['max_inflight'] >= 2, 'tables never overlapped in flight'


if __name__ == '__main__':
    import pytest
    raise SystemExit(pytest.main([__file__, '-q']))
