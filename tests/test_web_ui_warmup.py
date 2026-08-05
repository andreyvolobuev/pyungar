"""Startup warm-up: pay the preflop solve cost before the player sits down.

Measured on the real service: the bot's first preflop decision costs 20-30s and
the same situation asked again costs 0.00s, because resolved preflop nodes are
cached and the cache is shared by every table. Only the small blind's opening
node is precomputed at boot, so the bot's replies as big blind are all cold.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack import settings
from deepstack.services.bot.hand_replay import replay_hand
from deepstack.services.bot.schemas import DecisionRequest
from deepstack.services.webui.bot_client import BotError
from deepstack.services.webui.warmup import Warmup, opening_lines


class RecordingClient:
    def __init__(self, error=None):
        self.asked = []
        self.dropped = []
        self.error = error

    def decide_raw(self, payload):
        self.asked.append(payload)
        if self.error:
            raise self.error
        return {'action': 'call', 'engine': 'fake', 'compute_ms': 1.0,
                'queue_ms': 0.0, 'decision_index': 0}

    def drop_table(self, table_id):
        self.dropped.append(table_id)


def finish(warmup, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = warmup.status()
        if status['state'] in ('done', 'failed'):
            return status
        time.sleep(0.005)
    raise AssertionError('warm-up never finished')


def test_lines_cover_the_openings_in_the_bots_own_tree():
    # bet_sizing_first_action[PREFLOP] is [0.5, 1.0] of the pot after a call,
    # which from the small blind is raise-to 2BB and 3BB, plus the shove.
    amounts = [action['amount']
               for line in opening_lines()
               for action in line['actions'] if action['action'] == 'raise']
    assert amounts == [2 * settings.big_blind, 3 * settings.big_blind,
                       settings.stack]
    assert any(line['label'] == 'limp' for line in opening_lines())


def test_every_warmup_request_is_one_the_bot_would_accept():
    for line in opening_lines():
        payload = {'table_id': 'w', 'hand_id': 'warmup', 'position': 'bb',
                   'hole_cards': ['Ah', 'Kd'], 'board': [], 'actions': line['actions']}
        parsed = DecisionRequest(**payload)
        state = replay_hand(parsed.board_internal, parsed.actions_internal)
        assert not state.hand_finished, line['label']
        assert state.current_player == parsed.position_internal, line['label']


def test_warmup_asks_every_line_and_cleans_up_after_itself():
    client = RecordingClient()
    warmup = Warmup(client)
    assert warmup.status()['state'] == 'idle'

    warmup.start()
    status = finish(warmup)

    assert status['state'] == 'done'
    assert status['done'] == status['total'] == len(opening_lines())
    assert len(client.asked) == len(opening_lines())
    assert client.dropped == [f'warmup-{i}' for i in range(len(opening_lines()))]
    assert all(ask['position'] == 'bb' for ask in client.asked)


def test_a_failing_bot_stops_the_warmup_without_taking_the_ui_down():
    client = RecordingClient(error=BotError('unreachable', 'bot is down'))
    warmup = Warmup(client)
    warmup.start()
    status = finish(warmup)

    assert status['state'] == 'failed'
    assert 'bot is down' in status['message']
    assert len(client.asked) == 1, 'it gives up rather than hammering a dead bot'
    assert client.dropped == ['warmup-0'], 'the scratch table is still cleaned up'


def test_starting_twice_does_not_double_the_work():
    client = RecordingClient()
    warmup = Warmup(client)
    warmup.start()
    warmup.start()
    finish(warmup)
    assert len(client.asked) == len(opening_lines())
