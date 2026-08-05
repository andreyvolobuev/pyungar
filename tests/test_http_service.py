"""HTTP layer: endpoints, error mapping, auth (M6). Random engine — fast."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
from fastapi.testclient import TestClient

from deepstack.services.bot.app import create_app
from deepstack.services.bot.config import ServerConfig


def make_client(**config_overrides):
    config = ServerConfig(engine='random', **config_overrides)
    return TestClient(create_app(config))


def payload(**overrides):
    body = {
        'table_id': 't1',
        'hand_id': 'h1',
        'position': 'sb',
        'hole_cards': ['As', 'Kd'],
        'board': [],
        'actions': [],
    }
    body.update(overrides)
    return body


def test_decision_happy_path():
    client = make_client()
    r = client.post('/v1/decision', json=payload())
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['action'] in ('fold', 'call', 'raise')
    assert data['engine'] == 'random'
    assert data['table_id'] == 't1' and data['hand_id'] == 'h1'
    assert data['decision_index'] == 0
    assert data['compute_ms'] >= 0
    if data['action'] == 'raise':
        assert isinstance(data['amount'], int)
    else:
        assert 'amount' not in data


def test_full_hand_over_multiple_requests():
    """The service plays SB through a whole hand; opponent calls/checks."""
    from deepstack.cards import card_tools
    from deepstack.settings import Players
    from deepstack.services.bot.hand_replay import replay_hand

    client = make_client()
    boards = {0: [], 1: ['7h', '8d', '2c'], 2: ['7h', '8d', '2c', 'Jd'],
              3: ['7h', '8d', '2c', 'Jd', 'Qs']}

    def to_internal(items):
        out = []
        for it in items:
            conv = {'actor': Players.P1 if it['actor'] == 'sb' else Players.P2,
                    'action': it['action']}
            if 'amount' in it:
                conv['amount'] = it['amount']
            out.append(conv)
        return out

    def current_state(actions):
        for street in (0, 1, 2, 3):
            board_int = [card_tools.string_to_card(c) for c in boards[street]]
            try:
                return boards[street], replay_hand(board_int, to_internal(actions))
            except Exception:
                continue
        raise AssertionError('inconsistent history')

    actions = []
    decisions = 0
    for _ in range(40):
        board, state = current_state(actions)
        if state.hand_finished:
            break
        cp_idx = state.current_player - 1
        facing = state.bets[cp_idx] < state.bets[1 - cp_idx]
        if state.current_player == Players.P1:  # bot's turn
            r = client.post('/v1/decision', json=payload(
                board=board, actions=actions))
            assert r.status_code == 200, r.text
            data = r.json()
            assert data['decision_index'] == decisions
            decisions += 1
            item = {'actor': 'sb', 'action': data['action']}
            if data['action'] == 'raise':
                item['amount'] = data['amount']
            elif data['action'] == 'call' and not facing:
                item['action'] = 'check'
            actions.append(item)
            if data['action'] == 'fold':
                break
        else:
            actions.append({'actor': 'bb',
                            'action': 'call' if facing else 'check'})
    else:
        raise AssertionError('hand did not finish')
    assert decisions >= 1


def test_replay_errors_are_400_with_code():
    client = make_client()
    cases = [
        (payload(actions=[{'actor': 'bb', 'action': 'call'}]), 'wrong_actor'),
        (payload(actions=[{'actor': 'sb', 'action': 'check'}]), 'illegal_action'),
        (payload(board=['7h', '8d', '2c']), 'board_mismatch'),
        (payload(position='bb'), 'not_our_turn'),
        (payload(position='bb',
                 actions=[{'actor': 'sb', 'action': 'fold'}]), 'hand_finished'),
    ]
    for i, (body, code) in enumerate(cases):
        body['table_id'] = f'err-{i}'  # isolate sessions between cases
        r = client.post('/v1/decision', json=body)
        assert r.status_code == 400, r.text
        assert r.json()['error']['code'] == code


def test_desync_is_409():
    client = make_client()
    r1 = client.post('/v1/decision', json=payload())
    assert r1.status_code == 200
    r2 = client.post('/v1/decision', json=payload(
        board=['7h', '8d', '2c'],
        actions=[{'actor': 'sb', 'action': 'raise', 'amount': 19000},
                 {'actor': 'bb', 'action': 'call'},
                 {'actor': 'bb', 'action': 'check'}]))
    assert r2.status_code == 409, r2.text
    assert r2.json()['error']['code'] == 'history_desync'


def test_malformed_body_is_422():
    client = make_client()
    r = client.post('/v1/decision', json={'table_id': 't1'})
    assert r.status_code == 422


def test_health():
    client = make_client()
    r = client.get('/v1/health')
    assert r.status_code == 200
    data = r.json()
    assert data['status'] == 'ok'
    assert data['engine'] == 'random'
    assert 'device' in data
    assert data['tables_active'] == 0
    assert data['max_parallel_solves'] >= 1
    assert data['uptime_s'] >= 0


def test_tables_listing_and_delete():
    client = make_client()
    client.post('/v1/decision', json=payload(table_id='tX'))
    r = client.get('/v1/tables')
    assert r.status_code == 200
    tables = r.json()['tables']
    assert len(tables) == 1 and tables[0]['table_id'] == 'tX'

    r = client.delete('/v1/tables/tX')
    assert r.status_code == 204
    r = client.delete('/v1/tables/tX')
    assert r.status_code == 404
    assert client.get('/v1/tables').json()['tables'] == []


def test_auth_required_when_token_configured():
    client = make_client(auth_token='secret123')
    assert client.post('/v1/decision', json=payload()).status_code == 401
    assert client.post('/v1/decision', json=payload(),
                       headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert client.post('/v1/decision', json=payload(),
                       headers={'Authorization': 'Bearer secret123'}).status_code == 200
    assert client.get('/v1/health',
                      headers={'Authorization': 'Bearer secret123'}).status_code == 200


def test_no_auth_needed_without_token():
    client = make_client()
    assert client.post('/v1/decision', json=payload()).status_code == 200


def test_real_models_are_the_default():
    """No flags -> real checkpoints; mock is an explicit opt-in for dev/tests."""
    assert ServerConfig().models == 'real'
    assert ServerConfig().engine == 'deepstack'

    from deepstack.services.bot.models import ModelProvider
    import inspect
    assert inspect.signature(ModelProvider.__init__).parameters['mode'].default == 'real'


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
