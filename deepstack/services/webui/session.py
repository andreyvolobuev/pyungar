"""The live table: one match, one bot seat, one background solve at a time.

A solve takes seconds to tens of seconds, far too long to hold an HTTP request
open, so the bot thinks on a worker thread while the browser polls. All state
transitions happen under one lock; the only thing done outside it is the HTTP
call to the bot, which is safe because the human is locked out of acting while
the bot is thinking.

`version` increments on every observable change, so the browser can poll
cheaply and know whether anything moved.
"""

import threading
import time

from deepstack import settings
from deepstack.services.webui.bot_client import BotError
from deepstack.services.webui.game import IllegalActionError, Match

IDLE = 'idle'
AWAITING_HUMAN = 'awaiting_human'
BOT_THINKING = 'bot_thinking'
HAND_OVER = 'hand_over'
ERROR = 'error'


class SessionError(Exception):
    """A request that does not fit the current state of the table."""

    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


class TableSession:
    def __init__(self, bot_client, clock=time.monotonic):
        self._bot = bot_client
        self._clock = clock
        self._lock = threading.RLock()
        self._version = 0
        self._worker = None
        self._thinking_since = None
        self._error = None
        self._debug: list = []
        self.match = Match()

    # -- queries ------------------------------------------------------------

    @property
    def table_id(self) -> str:
        return f'ui-{self.match.match_id}'

    def status(self) -> str:
        hand = self.match.current_hand
        if self._error is not None:
            return ERROR
        if hand is None:
            return IDLE
        if hand.finished:
            return HAND_OVER
        return BOT_THINKING if self._thinking_since is not None else AWAITING_HUMAN

    def snapshot(self) -> dict:
        with self._lock:
            hand = self.match.current_hand
            thinking_ms = (None if self._thinking_since is None
                           else round((self._clock() - self._thinking_since) * 1000))
            return {
                'version': self._version,
                'status': self.status(),
                'error': self._error,
                'table_id': self.table_id,
                'match': self.match.public_view(),
                'hand': self._hand_view(hand),
                'thinking_ms': thinking_ms,
                'debug': list(self._debug),
            }

    def peek(self) -> dict:
        """The bot's hole cards, on demand. The whole point of this UI."""
        with self._lock:
            hand = self.match.current_hand
            if hand is None:
                raise SessionError('no_hand', 'No hand in progress', 404)
            return {'hand_id': hand.hand_id, 'hole': hand.bot_hole_strings}

    def _hand_view(self, hand):
        if hand is None:
            return None
        view = hand.public_view()
        view['action_seq'] = len(hand.actions)
        return view

    # -- commands -----------------------------------------------------------

    def new_match(self):
        with self._lock:
            self._detach_worker()
            self.match = Match()
            self._error = None
            self._debug = []
            self._thinking_since = None
            self._bump()

    def next_hand(self):
        """Settle whatever came before, then deal. Also clears a failed hand."""
        with self._lock:
            if self.status() == BOT_THINKING:
                raise SessionError('bot_thinking', 'The bot is still thinking')
            hand = self.match.current_hand
            if hand is not None:
                if self._error is not None:
                    self.match.abandon_hand(hand)
                elif hand.finished:
                    self.match.finish_hand(hand)
                else:
                    raise SessionError('hand_in_progress',
                                       'Finish the current hand first')
            self._error = None
            self._debug = []
            self.match.new_hand()
            self._bump()
            self._advance()

    def act(self, action: str, amount: int = None, seq: int = None):
        with self._lock:
            hand = self.match.current_hand
            status = self.status()
            if status == ERROR:
                raise SessionError('hand_failed', self._error['message'])
            if hand is None:
                raise SessionError('no_hand', 'Deal a hand first', 404)
            if hand.finished:
                raise SessionError('hand_over', 'The hand is over')
            if status == BOT_THINKING:
                raise SessionError('bot_thinking', 'The bot is still thinking')
            if seq is not None and seq != len(hand.actions):
                # Stale click: the board moved between render and submit.
                raise SessionError('stale_action',
                                   f'Expected action #{len(hand.actions)}, got #{seq}')
            try:
                hand.apply('human', action, amount)
            except IllegalActionError as exc:
                raise SessionError('illegal_action', str(exc), 400) from exc
            self._bump()
            self._advance()

    # -- bot turn -----------------------------------------------------------

    def _advance(self):
        """Start the bot thinking if it is on turn. Caller holds the lock."""
        hand = self.match.current_hand
        if (hand is None or hand.finished or hand.to_act != 'bot'
                or self._thinking_since is not None or self._error is not None):
            return
        self._thinking_since = self._clock()
        self._worker = threading.Thread(target=self._think, args=(hand,),
                                        name='bot-solve', daemon=True)
        self._bump()
        self._worker.start()

    def _think(self, hand):
        """Worker: ask the bot, apply the answer, repeat while it is on turn."""
        while True:
            try:
                answer = self._bot.decide(self.table_id, hand)  # slow: no lock held
            except BotError as exc:
                with self._lock:
                    if self.match.current_hand is hand:
                        self._fail(exc.code, exc.message,
                                   retryable=not exc.fatal_for_hand)
                return

            with self._lock:
                if self.match.current_hand is not hand:
                    return  # match was reset while we were thinking
                # Read the street before applying: a closing action advances it,
                # and the decision belongs to the street it was made on.
                street = hand.street_name
                try:
                    hand.apply('bot', answer['action'], answer['amount'])
                except IllegalActionError as exc:
                    self._fail('bot_illegal_action',
                               f'Bot answered with an action we cannot apply: {exc}',
                               retryable=False)
                    return
                self._record_decision(hand, street, answer)
                if hand.finished or hand.to_act != 'bot':
                    self._thinking_since = None
                    self._bump()
                    return
                self._thinking_since = self._clock()
                self._bump()

    def _record_decision(self, hand, street: str, answer):
        response = answer['response']
        self._debug.append({
            'hand_id': hand.hand_id,
            'street': street,
            'action': answer['action'],
            'amount': answer['amount'],
            'decision_index': response.get('decision_index'),
            'engine': response.get('engine'),
            'compute_ms': response.get('compute_ms'),
            'queue_ms': response.get('queue_ms'),
            'request': answer['request'],
            'response': response,
        })

    def _fail(self, code: str, message: str, retryable: bool):
        self._thinking_since = None
        self._error = {'code': code, 'message': message, 'retryable': retryable}
        self._bump()

    def retry(self):
        """Re-ask the bot after a transient failure (service was down)."""
        with self._lock:
            if self._error is None:
                raise SessionError('nothing_to_retry', 'No failure to retry')
            if not self._error.get('retryable'):
                raise SessionError('not_retryable',
                                   'This hand cannot be resumed; deal a new one')
            self._error = None
            self._bump()
            self._advance()

    # -- internals ----------------------------------------------------------

    def _bump(self):
        self._version += 1

    def _detach_worker(self):
        # The worker checks `current_hand is hand` after every solve, so
        # replacing the match is enough to make it retire on its own.
        self._worker = None
        self._thinking_since = None
