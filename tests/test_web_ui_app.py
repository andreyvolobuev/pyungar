"""The HTTP surface the browser talks to: status codes and payload shape."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
from fastapi.testclient import TestClient

from deepstack import settings
from deepstack.services.webui.app import create_app
from deepstack.services.webui.bot_client import BotError


class FakeClient:
    def __init__(self, action='call', amount=None, error=None):
        self.action = action
        self.amount = amount
        self.error = error
        self.calls = 0

    def health(self):
        if self.error:
            raise self.error
        return {'status': 'ok', 'engine': 'fake'}

    def decide(self, table_id, hand):
        self.calls += 1
        if self.error:
            raise self.error
        return {
            'action': self.action, 'amount': self.amount,
            'request': {'table_id': table_id, 'hand_id': hand.hand_id},
            'response': {'action': self.action, 'engine': 'fake',
                         'compute_ms': 7.0, 'queue_ms': 0.0,
                         'decision_index': self.calls - 1},
        }


@pytest.fixture
def client():
    bot = FakeClient()
    app = create_app(bot_url='http://bot.test', bot_client=bot, warm=False)
    with TestClient(app) as test_client:
        test_client.bot = bot
        yield test_client


def settled(client, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get('/api/state').json()
        if state['status'] != 'bot_thinking':
            return state
        time.sleep(0.005)
    raise AssertionError('the bot never finished thinking')


def test_index_is_served():
    bot = FakeClient()
    app = create_app(bot_url='http://bot.test', bot_client=bot, warm=False)
    with TestClient(app) as test_client:
        reply = test_client.get('/')
        assert reply.status_code == 200
        assert 'text/html' in reply.headers['content-type']


def test_initial_state_is_idle(client):
    state = client.get('/api/state').json()
    assert state['status'] == 'idle'
    assert state['hand'] is None
    assert state['match']['stacks'] == {'human': settings.stack,
                                        'bot': settings.stack}
    assert state['match']['big_blind'] == settings.big_blind


def test_dealing_returns_the_new_state(client):
    state = client.post('/api/hand/next').json()
    assert state['hand']['hand_id']
    assert state['hand']['human']['hole']
    assert state['hand']['bot']['hole'] is None
    assert state['hand']['legal']['to_call'] == settings.big_blind - settings.small_blind


def test_playing_a_hand_through_the_api(client):
    client.post('/api/hand/next')
    state = settled(client)
    reply = client.post('/api/action',
                        json={'action': 'fold', 'seq': state['hand']['action_seq']})
    assert reply.status_code == 200
    state = settled(client)
    assert state['status'] == 'hand_over'
    assert state['hand']['result']['winner'] == 'bot'
    assert state['hand']['bot']['hole'] is None, 'a fold is not a showdown'


def test_browser_payloads_with_explicit_nulls_are_accepted():
    # Regression: `amount: int = None` types the field as int, so the explicit
    # `"amount": null` the browser sends on every fold/check/call was rejected
    # with a 422 and no move could be made from the UI at all.
    bot = FakeClient()
    app = create_app(bot_url='http://bot.test', bot_client=bot, warm=False)
    with TestClient(app) as test_client:
        test_client.post('/api/hand/next')
        state = settled(test_client)
        reply = test_client.post('/api/action', json={
            'action': 'call', 'amount': None, 'seq': state['hand']['action_seq']})
        assert reply.status_code == 200, reply.text


def test_illegal_action_is_400_with_a_reason(client):
    client.post('/api/hand/next')
    settled(client)
    reply = client.post('/api/action', json={'action': 'raise', 'amount': 150})
    assert reply.status_code == 400
    assert reply.json()['error']['code'] == 'illegal_action'
    assert 'outside' in reply.json()['error']['message']


def test_stale_sequence_is_409(client):
    client.post('/api/hand/next')
    settled(client)
    reply = client.post('/api/action', json={'action': 'call', 'seq': 99})
    assert reply.status_code == 409
    assert reply.json()['error']['code'] == 'stale_action'


def test_unknown_action_is_rejected_by_the_schema(client):
    client.post('/api/hand/next')
    settled(client)
    assert client.post('/api/action', json={'action': 'shove'}).status_code == 422


def test_peek_reveals_the_bot_hand(client):
    client.post('/api/hand/next')
    settled(client)
    reply = client.get('/api/peek')
    assert reply.status_code == 200
    assert len(reply.json()['hole']) == 2


def test_peek_before_dealing_is_404(client):
    assert client.get('/api/peek').status_code == 404


def test_debug_trail_carries_the_raw_exchange(client):
    client.post('/api/hand/next')
    settled(client)
    client.post('/api/action', json={'action': 'call'})
    state = settled(client)
    assert state['debug'], 'the bot acted, so there must be a trail'
    entry = state['debug'][0]
    assert entry['compute_ms'] == 7.0
    assert entry['request']['hand_id'] == state['hand']['hand_id']


def test_new_match_resets_the_score(client):
    client.post('/api/hand/next')
    settled(client)
    client.post('/api/action', json={'action': 'fold'})
    settled(client)
    client.post('/api/hand/next')
    settled(client)
    assert client.get('/api/state').json()['match']['hands_played'] == 1

    state = client.post('/api/match/new').json()
    assert state['match']['hands_played'] == 0
    assert state['status'] == 'idle'


def test_bot_health_is_proxied():
    bot = FakeClient()
    app = create_app(bot_url='http://bot.test', bot_client=bot, warm=False)
    with TestClient(app) as test_client:
        body = test_client.get('/api/bot/health').json()
        assert body['reachable'] is True
        assert body['health'] == {'status': 'ok', 'engine': 'fake'}
        assert body['warmup']['state'] == 'idle'


def test_bot_health_reports_an_unreachable_service():
    bot = FakeClient(error=BotError('unreachable', 'connection refused'))
    app = create_app(bot_url='http://bot.test', bot_client=bot, warm=False)
    with TestClient(app) as test_client:
        body = test_client.get('/api/bot/health').json()
        assert body['reachable'] is False
        assert body['code'] == 'unreachable'
