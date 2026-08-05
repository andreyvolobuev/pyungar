"""Module-level LRU caches survive concurrent get/put from many threads (M4).

The service runs parallel solves in one process; every module cache must
tolerate concurrent access. Max sizes are shrunk to force eviction churn —
the get()+move_to_end and put()+popitem races corrupt unlocked OrderedDicts.
"""

import os
import random
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack import settings
from deepstack.buckets import bucket_conversion
from deepstack.buckets import bucketer
from deepstack.cards import evaluator
from deepstack.solver import lookahead
from deepstack.cards import range_generator
from deepstack.solver import terminal_equity
from deepstack.nets import next_round_value


N_THREADS = 16
N_OPS = 4000
KEY_SPACE = 40


def expected_value(key):
    return ('value-for', key)


def hammer(get, put):
    errors = []

    def worker(tid):
        rng = random.Random(tid)
        try:
            for _ in range(N_OPS):
                key = ('board', rng.randrange(KEY_SPACE))
                item = get(key)
                if item is None:
                    put(key, expected_value(key))
                else:
                    assert item == expected_value(key), \
                        f'cache returned wrong value for {key}: {item}'
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(N_THREADS)]
    saved_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # force frequent context switches to expose races
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(saved_interval)
    assert not errors, f'{len(errors)} thread(s) failed, first: {errors[0]!r}'


CACHES = [
    ('lookahead_bucket', lookahead._bucket_cache_get, lookahead._bucket_cache_put,
     (settings, 'lookahead_bucket_cache_max_size')),
    ('lookahead_bucket_te', lookahead._bucket_te_cache_get, lookahead._bucket_te_cache_put,
     (settings, 'lookahead_bucket_te_cache_max_size')),
    ('terminal_equity', terminal_equity._cache_get, terminal_equity._cache_put,
     (settings, 'terminal_equity_cache_max_size')),
    ('next_round_value', next_round_value._cache_get, next_round_value._cache_put,
     (settings, 'next_round_value_cache_max_size')),
    ('bucket_conversion', bucket_conversion._cache_get, bucket_conversion._cache_put,
     (settings, 'bucket_conversion_cache_max_size')),
    ('bucketer', bucketer._cache_get, bucketer._cache_put,
     (bucketer, '_BUCKET_CACHE_MAX')),
    ('evaluator', evaluator._cache_get, evaluator._cache_put,
     (evaluator, '_STRENGTH_CACHE_MAX')),
    ('range_generator', range_generator._cache_get, range_generator._cache_put,
     (range_generator, '_RANGE_ORDER_CACHE_MAX')),
]


@pytest.mark.parametrize('name,get,put,size_attr', CACHES,
                         ids=[c[0] for c in CACHES])
def test_cache_concurrent_churn(name, get, put, size_attr, monkeypatch):
    module, attr = size_attr
    monkeypatch.setattr(module, attr, 2)  # force heavy eviction churn
    hammer(get, put)


def test_resolving_cache_concurrent_churn():
    from deepstack.solver.continual_resolving import _ResolvingCache
    cache = _ResolvingCache(max_size=2)
    hammer(cache.get, cache.put)


def test_lazy_tables_concurrent_first_init(monkeypatch):
    from deepstack.cards import card_tools
    monkeypatch.setattr(card_tools, '_HAND_SUIT_PERMS', None)

    results = []
    errors = []

    def worker():
        try:
            results.append(card_tools.hand_suit_perm_table())
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(N_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f'first: {errors[0]!r}'
    for r in results[1:]:
        assert (r == results[0]).all()


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
