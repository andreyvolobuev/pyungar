"""Every field the browser reads must exist, and be a number where it counts.

A field the frontend reads but the server stopped sending does not fail loudly
in JavaScript — it becomes `undefined`, then NaN, and the player sees "NaN"
where their stack should be. This pins the payload so that break happens here
instead of on the felt.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
from fastapi.testclient import TestClient

from deepstack.services.webui.app import create_app

NUMBERS = [
    ('match', 'in_play'),
    ('match', 'human_pnl'),
    ('match', 'hands_played'),
    ('hand', 'pot'),
    ('hand', 'action_seq'),
]
SEAT_NUMBERS = ['bet', 'committed']
LEGAL_KEYS = ['can_fold', 'can_check', 'can_call', 'to_call', 'can_raise',
              'min_raise_to', 'max_raise_to']


class ScriptedClient:
    """Answers with whatever the script says, so hands reach every shape."""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.calls = 0

    def health(self):
        return {'status': 'ok', 'engine': 'fake'}

    def decide(self, table_id, hand):
        move = self.script[min(self.calls, len(self.script) - 1)] \
            if self.script else {'action': 'call', 'amount': None}
        self.calls += 1
        return {'action': move['action'], 'amount': move.get('amount'),
                'request': {}, 'response': {'action': move['action'],
                                            'engine': 'fake', 'compute_ms': 1.0,
                                            'queue_ms': 0.0, 'decision_index': 0}}


@pytest.fixture
def client():
    app = create_app(bot_url='http://bot.test',
                     bot_client=ScriptedClient(), warm=False)
    with TestClient(app) as test_client:
        yield test_client


def settled(client):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = client.get('/api/state').json()
        if state['status'] != 'bot_thinking':
            return state
        time.sleep(0.005)
    raise AssertionError('the bot never finished thinking')


def check_snapshot(state):
    assert set(state) >= {'version', 'status', 'error', 'match', 'hand'}

    match = state['match']
    assert set(match['stacks']) == {'human', 'bot'}
    for section, key in NUMBERS:
        if section == 'hand' and state['hand'] is None:
            continue
        value = state[section][key]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), \
            f'{section}.{key} is {value!r}, which renders as NaN'

    hand = state['hand']
    if hand is None:
        return
    assert set(hand) >= {'hand_id', 'street', 'board', 'pot', 'to_act',
                         'finished', 'actions', 'result', 'legal', 'action_seq',
                         'human', 'bot'}
    for seat in ('human', 'bot'):
        side = hand[seat]
        assert side['position'] in ('sb', 'bb')
        for key in SEAT_NUMBERS:
            assert isinstance(side[key], int), f'hand.{seat}.{key} is {side[key]!r}'
    if hand['legal'] is not None:
        assert set(hand['legal']) == set(LEGAL_KEYS)
    if hand['result'] is not None:
        result = hand['result']
        assert set(result) >= {'winner', 'reason', 'delta', 'human_hole',
                               'bot_hole', 'board', 'pot'}
        assert set(result['delta']) == {'human', 'bot'}


def test_idle_snapshot_is_complete(client):
    check_snapshot(client.get('/api/state').json())


def test_snapshot_stays_complete_through_a_whole_hand(client):
    client.post('/api/hand/next')
    state = settled(client)
    check_snapshot(state)

    guard = 0
    while state['status'] == 'awaiting_human' and guard < 20:
        guard += 1
        legal = state['hand']['legal']
        move = {'action': 'check' if legal['can_check'] else 'call',
                'amount': None, 'seq': state['hand']['action_seq']}
        client.post('/api/action', json=move)
        state = settled(client)
        check_snapshot(state)

    assert state['hand']['finished'], 'the hand should have run to the end'
    check_snapshot(state)


def test_exactly_one_seat_holds_the_button(client):
    seen = set()
    for _ in range(4):
        client.post('/api/hand/next')
        state = settled(client)
        hand = state['hand']
        buttons = [seat for seat in ('human', 'bot') if hand[seat]['position'] == 'sb']
        assert buttons == [buttons[0]] and len(buttons) == 1, \
            'heads-up: the small blind is the button, and there is only one'
        seen.add(buttons[0])
        while not state['hand']['finished']:
            legal = state['hand']['legal']
            client.post('/api/action', json={
                'action': 'fold' if legal['can_fold'] else 'check',
                'amount': None, 'seq': state['hand']['action_seq']})
            state = settled(client)
    assert seen == {'human', 'bot'}, 'the button must alternate'


def test_street_bets_never_exceed_what_was_committed(client):
    client.post('/api/hand/next')
    state = settled(client)
    guard = 0
    while state['status'] == 'awaiting_human' and guard < 20:
        guard += 1
        for seat in ('human', 'bot'):
            side = state['hand'][seat]
            assert 0 <= side['bet'] <= side['committed'], \
                f'{seat}: street bet {side["bet"]} vs committed {side["committed"]}'
        legal = state['hand']['legal']
        client.post('/api/action', json={
            'action': 'check' if legal['can_check'] else 'call',
            'amount': None, 'seq': state['hand']['action_seq']})
        state = settled(client)
