"""Pay the bot's preflop solve cost at startup instead of at the table.

Measured on this machine: the bot's very first preflop decision costs 20–30
seconds, and the same situation asked again costs 0.00s. The service caches
resolved preflop nodes and shares that cache across every table, so the wait is
per *situation*, not per hand — and the situations a heads-up hand can open
with are a short list.

Only the small blind's opening node is precomputed when the service boots, so
every decision the bot makes as the big blind is cold. This walks that handful
of openings once, over the ordinary public protocol, before the human sits
down. Off-tree raise sizes (anything but a min-raise, a pot-raise or a shove)
still cost a full re-solve the first time they are seen — those cannot be
enumerated in advance.
"""

import threading
import time

from deepstack import settings
from deepstack.services.webui.bot_client import BotError

_BB = settings.big_blind


def _line(label, actions):
    return {'label': label, 'actions': actions}


def opening_lines() -> list:
    """The small blind's openings that live in the bot's own lookahead tree.

    bet_sizing_first_action[PREFLOP] is [0.5, 1.0] of the pot after a call, so
    from the small blind those are raise-to 2BB and 3BB, plus the shove.
    """
    return [
        _line('limp', [{'actor': 'sb', 'action': 'call'}]),
        _line('min-raise', [{'actor': 'sb', 'action': 'raise', 'amount': 2 * _BB}]),
        _line('pot-raise', [{'actor': 'sb', 'action': 'raise', 'amount': 3 * _BB}]),
        _line('shove', [{'actor': 'sb', 'action': 'raise', 'amount': settings.stack}]),
    ]


class Warmup:
    """Runs the opening lines once, in the background, and reports progress."""

    def __init__(self, client, lines=None):
        self._client = client
        self._lines = lines if lines is not None else opening_lines()
        self._lock = threading.Lock()
        self._state = 'idle'          # idle | running | done | failed
        self._done = 0
        self._started = None
        self._elapsed = 0.0
        self._message = None

    def status(self) -> dict:
        with self._lock:
            elapsed = (self._elapsed if self._started is None
                       else time.monotonic() - self._started)
            return {
                'state': self._state,
                'done': self._done,
                'total': len(self._lines),
                'elapsed_s': round(elapsed, 1),
                'message': self._message,
            }

    def start(self):
        with self._lock:
            # Already running or already paid for: re-solving these lines would
            # cost minutes of solver time for cache entries that already exist.
            if self._state in ('running', 'done'):
                return
            self._state = 'running'
            self._done = 0
            self._started = time.monotonic()
            self._message = None
        threading.Thread(target=self._run, name='bot-warmup', daemon=True).start()

    def _run(self):
        for index, line in enumerate(self._lines):
            table = f'warmup-{index}'
            try:
                self._client.decide_raw({
                    'table_id': table,
                    'hand_id': 'warmup',
                    'position': 'bb',
                    'hole_cards': ['Ah', 'Kd'],
                    'board': [],
                    'actions': line['actions'],
                })
            except BotError as exc:
                with self._lock:
                    self._state = 'failed'
                    self._started = None
                    self._message = f'{line["label"]}: {exc.message}'
                return
            finally:
                self._client.drop_table(table)
            with self._lock:
                self._done = index + 1

        with self._lock:
            self._elapsed = time.monotonic() - self._started
            self._started = None
            self._state = 'done'
