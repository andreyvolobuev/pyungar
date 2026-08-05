"""TableManager: sessions, hand transitions, idempotency, desync, TTL (M5)."""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack.settings import Players
from deepstack.services.bot.schemas import DecisionRequest
from deepstack.services.bot.table_manager import TableManager, ServiceError


class StubEngine:
    """Scriptable engine that records every call."""

    name = 'stub'

    def __init__(self, script=None, delay=0.0):
        self.script = list(script or [])
        self.delay = delay
        self.started_hands = []
        self.act_calls = []
        self.position = None

    def start_new_hand(self, position, hole_cards):
        self.position = position
        self.started_hands.append((position, list(hole_cards)))

    def act(self, state):
        self.act_calls.append(state)
        if self.delay:
            time.sleep(self.delay)
        if self.script:
            return self.script.pop(0)
        return {'action': 'call'}


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def req(table='t1', hand='h1', position='sb', hole=('As', 'Kd'),
        board=(), actions=()):
    return DecisionRequest.model_validate({
        'table_id': table, 'hand_id': hand, 'position': position,
        'hole_cards': list(hole), 'board': list(board),
        'actions': [dict(a) for a in actions],
    })


def make_manager(engines=None, **kwargs):
    """engines: list to collect created stub engines."""
    engines = engines if engines is not None else []

    def factory():
        eng = StubEngine()
        engines.append(eng)
        return eng

    kwargs.setdefault('engine_factory', factory)
    return TableManager(**kwargs)


def test_first_request_creates_session_and_starts_hand():
    engines = []
    mgr = make_manager(engines)
    resp = mgr.handle_decision(req())
    assert len(engines) == 1
    assert engines[0].started_hands == [(Players.P1, [48, 46])]
    assert resp.action == 'call'
    assert resp.engine == 'stub'
    assert resp.decision_index == 0
    assert resp.table_id == 't1' and resp.hand_id == 'h1'


def test_distinct_tables_get_distinct_engines():
    engines = []
    mgr = make_manager(engines)
    mgr.handle_decision(req(table='t1'))
    mgr.handle_decision(req(table='t2'))
    assert len(engines) == 2
    assert engines[0] is not engines[1]


def test_new_hand_id_starts_new_hand_same_engine():
    engines = []
    mgr = make_manager(engines)
    mgr.handle_decision(req(hand='h1'))
    resp = mgr.handle_decision(req(hand='h2', position='bb', hole=('Qs', 'Qh'),
                                   actions=[{'actor': 'sb', 'action': 'raise',
                                             'amount': 300}]))
    assert len(engines) == 1
    assert engines[0].started_hands[-1] == (Players.P2, [40, 41])
    assert resp.decision_index == 0


def test_identical_repeat_returns_cached_response_without_engine_call():
    engines = []
    mgr = make_manager(engines)
    r1 = mgr.handle_decision(req())
    calls_after_first = len(engines[0].act_calls)
    r2 = mgr.handle_decision(req())
    assert len(engines[0].act_calls) == calls_after_first
    assert r1.model_dump() == r2.model_dump()


def test_decision_index_increments_across_hand():
    engines = []
    mgr = make_manager(engines)
    r1 = mgr.handle_decision(req())  # stub answers call (limp)
    assert r1.decision_index == 0
    # BB checks; flop; BB checks; now SB decision #2
    r2 = mgr.handle_decision(req(
        board=('7h', '8d', '2c'),
        actions=[{'actor': 'sb', 'action': 'call'},
                 {'actor': 'bb', 'action': 'check'},
                 {'actor': 'bb', 'action': 'check'}]))
    assert r2.decision_index == 1


def test_non_prefix_history_is_desync():
    mgr = make_manager()
    mgr.handle_decision(req(
        actions=[{'actor': 'sb', 'action': 'raise', 'amount': 300},
                 {'actor': 'bb', 'action': 'raise', 'amount': 900}]))
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req(
            actions=[{'actor': 'sb', 'action': 'raise', 'amount': 600},
                     {'actor': 'bb', 'action': 'raise', 'amount': 1200},
                     {'actor': 'sb', 'action': 'call'},
                     {'actor': 'bb', 'action': 'check'}]))
    assert exc_info.value.code == 'history_desync'


def test_bot_echo_mismatch_is_desync():
    engines = []
    mgr = make_manager(engines)
    mgr.handle_decision(req())  # stub answers 'call'
    # Client claims the bot raised — contradicts the bot's actual answer.
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req(
            board=('7h', '8d', '2c'),
            actions=[{'actor': 'sb', 'action': 'raise', 'amount': 300},
                     {'actor': 'bb', 'action': 'call'},
                     {'actor': 'bb', 'action': 'check'}]))
    assert exc_info.value.code == 'history_desync'


def test_check_echo_accepted_for_call_response():
    """Bot answers 'call' with equal bets; client legitimately logs 'check'."""
    engines = []
    mgr = make_manager(engines)
    mgr.handle_decision(req(position='bb',
                            actions=[{'actor': 'sb', 'action': 'call'}]))
    # Bot (BB) answered call==check; next decision on the flop.
    resp = mgr.handle_decision(req(
        position='bb', board=('7h', '8d', '2c'),
        actions=[{'actor': 'sb', 'action': 'call'},
                 {'actor': 'bb', 'action': 'check'}]))
    assert resp.decision_index == 1


def test_hole_cards_changed_mid_hand_rejected():
    mgr = make_manager()
    mgr.handle_decision(req())
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req(hole=('Qs', 'Qh'),
                                actions=[{'actor': 'sb', 'action': 'call'},
                                         {'actor': 'bb', 'action': 'check'},
                                         {'actor': 'bb', 'action': 'check'}],
                                board=('7h', '8d', '2c')))
    assert exc_info.value.code == 'hole_cards_changed'


def test_not_our_turn_rejected():
    mgr = make_manager()
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req(position='bb'))  # preflop, SB to act
    assert exc_info.value.code == 'not_our_turn'


def test_finished_hand_rejected():
    mgr = make_manager()
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req(position='bb',
                                actions=[{'actor': 'sb', 'action': 'fold'}]))
    assert exc_info.value.code == 'hand_finished'


def test_concurrent_duplicate_requests_solve_once():
    engines = []
    mgr = make_manager(engines)

    def factory():
        eng = StubEngine(delay=0.15)
        engines.append(eng)
        return eng

    mgr = TableManager(engine_factory=factory)
    results = []
    threads = [threading.Thread(
        target=lambda: results.append(mgr.handle_decision(req())))
        for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(engines[0].act_calls) == 1
    assert results[0].model_dump() == results[1].model_dump()


def test_tables_overlap_but_semaphore_1_serializes_solves():
    def run(sem_size):
        engines = []

        def factory():
            eng = StubEngine(delay=0.2)
            engines.append(eng)
            return eng

        mgr = TableManager(engine_factory=factory,
                           max_parallel_solves=sem_size)
        start = time.monotonic()
        threads = [
            threading.Thread(target=mgr.handle_decision, args=(req(table='tA'),)),
            threading.Thread(target=mgr.handle_decision, args=(req(table='tB'),)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return time.monotonic() - start

    assert run(sem_size=2) < 0.35   # overlapped
    assert run(sem_size=1) >= 0.38  # serialized


def test_idle_tables_evicted_after_ttl():
    engines = []
    clock = FakeClock()
    mgr = make_manager(engines, idle_ttl_s=100, clock=clock)
    mgr.handle_decision(req(table='t1'))
    clock.now += 200
    mgr.handle_decision(req(table='t2'))
    tables = {t['table_id'] for t in mgr.list_tables()}
    assert tables == {'t2'}


def test_explicit_delete():
    mgr = make_manager()
    mgr.handle_decision(req(table='t1'))
    assert mgr.delete_table('t1') is True
    assert mgr.delete_table('t1') is False
    assert mgr.list_tables() == []


def test_midhand_resume_maps_to_session_lost():
    from deepstack.solver.continual_resolving import MidHandResumeError

    class LosesStateEngine(StubEngine):
        def act(self, state):
            raise MidHandResumeError('cannot resume mid-hand')

    engines = []

    def factory():
        eng = LosesStateEngine()
        engines.append(eng)
        return eng

    mgr = TableManager(engine_factory=factory)
    with pytest.raises(ServiceError) as exc_info:
        mgr.handle_decision(req())
    assert exc_info.value.code == 'session_lost'


def test_list_tables_reports_state():
    clock = FakeClock()
    mgr = make_manager(clock=clock)
    mgr.handle_decision(req(table='t1', hand='h7'))
    clock.now += 5
    info = mgr.list_tables()
    assert info == [{'table_id': 't1', 'hand_id': 'h7',
                     'decision_index': 1, 'idle_s': 5.0}]


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
