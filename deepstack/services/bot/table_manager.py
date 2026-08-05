"""Per-table sessions: hand transitions, idempotency, desync detection.

One TableSession per table_id owns one stateful engine. The client always
sends the full hand history; the session enforces that consecutive requests
within a hand are consistent (previous history is a strict prefix, and the
first appended action echoes the bot's own last answer), returns the cached
response for exact retries (engines are stochastic — never re-solve the same
decision), and detects new hands by hand_id change.
"""

import threading
import time

from deepstack.solver.continual_resolving import MidHandResumeError
from deepstack.services.bot.hand_replay import replay_hand
from deepstack.services.bot.schemas import DecisionRequest, DecisionResponse, request_fingerprint


class ServiceError(Exception):
    """Session-level protocol violation, mapped to an HTTP error by the app."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class TableSession:
    def __init__(self, engine, clock):
        self.engine = engine
        self.lock = threading.Lock()
        self.hand_id = None
        self.position = None
        self.hole_cards = None
        self.prev_actions = None       # history at the last answered request
        self.last_bot_action = None    # internal action item the bot answered
        self.prev_fingerprint = None
        self.prev_response = None
        self.decision_count = 0
        self.last_activity = clock()


class TableManager:
    def __init__(self, engine_factory, max_parallel_solves: int = 1,
                 idle_ttl_s: float = 3600.0, clock=time.monotonic):
        self._engine_factory = engine_factory
        self._solve_semaphore = threading.BoundedSemaphore(
            max(1, int(max_parallel_solves)))
        self._idle_ttl_s = idle_ttl_s
        self._clock = clock
        self._sessions: dict[str, TableSession] = {}
        self._registry_lock = threading.Lock()

    # -- public API ---------------------------------------------------------

    def handle_decision(self, req: DecisionRequest) -> DecisionResponse:
        session = self._get_or_create_session(req.table_id)
        with session.lock:
            session.last_activity = self._clock()

            fingerprint = request_fingerprint(req)
            if req.hand_id == session.hand_id and \
                    fingerprint == session.prev_fingerprint:
                return session.prev_response  # exact retry: never re-solve

            if req.hand_id != session.hand_id:
                self._start_hand(session, req)
            else:
                self._check_hand_consistency(session, req)

            state = replay_hand(req.board_internal, req.actions_internal)
            if state.hand_finished:
                raise ServiceError('hand_finished',
                                   'No decision: the hand is already over')
            if state.current_player != session.position:
                raise ServiceError('not_our_turn',
                                   f'Player {state.current_player} acts, '
                                   f'we are {session.position}')

            queued = time.perf_counter()
            with self._solve_semaphore:
                started = time.perf_counter()
                try:
                    action = session.engine.act(state)
                except MidHandResumeError as e:
                    raise ServiceError(
                        'session_lost',
                        'Solver state for this hand was lost (restart/eviction); '
                        'cannot resume mid-hand. Start a new hand.') from e
            done = time.perf_counter()
            queue_ms = (started - queued) * 1000.0
            compute_ms = (done - started) * 1000.0

            response = DecisionResponse(
                table_id=req.table_id,
                hand_id=req.hand_id,
                action=action['action'],
                amount=action.get('amount'),
                engine=session.engine.name,
                compute_ms=round(compute_ms, 3),
                queue_ms=round(queue_ms, 3),
                decision_index=session.decision_count,
            )

            session.decision_count += 1
            session.prev_actions = req.actions_internal
            session.last_bot_action = self._to_internal_item(
                session.position, action)
            session.prev_fingerprint = fingerprint
            session.prev_response = response
            return response

    def list_tables(self) -> list:
        now = self._clock()
        with self._registry_lock:
            self._evict_idle(now)
            return [{'table_id': tid,
                     'hand_id': s.hand_id,
                     'decision_index': s.decision_count,
                     'idle_s': round(now - s.last_activity, 3)}
                    for tid, s in self._sessions.items()]

    def delete_table(self, table_id: str) -> bool:
        with self._registry_lock:
            return self._sessions.pop(table_id, None) is not None

    # -- internals ----------------------------------------------------------

    def _get_or_create_session(self, table_id: str) -> TableSession:
        with self._registry_lock:
            self._evict_idle(self._clock())
            session = self._sessions.get(table_id)
            if session is None:
                session = TableSession(self._engine_factory(), self._clock)
                self._sessions[table_id] = session
            return session

    def _evict_idle(self, now: float):
        stale = [tid for tid, s in self._sessions.items()
                 if now - s.last_activity > self._idle_ttl_s]
        for tid in stale:
            del self._sessions[tid]

    def _start_hand(self, session: TableSession, req: DecisionRequest):
        session.hand_id = req.hand_id
        session.position = req.position_internal
        session.hole_cards = req.hole_cards_internal
        session.prev_actions = None
        session.last_bot_action = None
        session.prev_fingerprint = None
        session.prev_response = None
        session.decision_count = 0
        session.engine.start_new_hand(session.position, session.hole_cards)

    def _check_hand_consistency(self, session: TableSession,
                                req: DecisionRequest):
        if req.hole_cards_internal != session.hole_cards:
            raise ServiceError('hole_cards_changed',
                               'Hole cards changed within one hand_id')
        if req.position_internal != session.position:
            raise ServiceError('history_desync',
                               'Position changed within one hand_id')
        if session.prev_actions is None:
            return

        actions = req.actions_internal
        prev = session.prev_actions
        if len(actions) <= len(prev) or actions[:len(prev)] != prev:
            raise ServiceError(
                'history_desync',
                'Actions are not an extension of the previously seen history')
        if not self._echo_matches(session, actions[len(prev)]):
            raise ServiceError(
                'history_desync',
                "History does not echo the bot's last answered action")

    @staticmethod
    def _echo_matches(session: TableSession, item: dict) -> bool:
        bot = session.last_bot_action
        if item.get('actor') != bot['actor']:
            return False
        if bot['action'] == 'call':
            return item.get('action') in ('call', 'check')
        if bot['action'] == 'raise':
            return (item.get('action') == 'raise'
                    and item.get('amount') == bot.get('amount'))
        return item.get('action') == bot['action']

    @staticmethod
    def _to_internal_item(position: int, action: dict) -> dict:
        item = {'actor': position, 'action': action['action']}
        if action['action'] == 'raise':
            item['amount'] = action['amount']
        return item
