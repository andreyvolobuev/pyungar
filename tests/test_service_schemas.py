"""Protocol schemas: validation and conversion to internal types (M2)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest
from pydantic import ValidationError

from deepstack.settings import Players
from deepstack.services.bot.schemas import (
    DecisionRequest, DecisionResponse, request_fingerprint)


def make_request(**overrides):
    payload = {
        'table_id': 'acr-3',
        'hand_id': 'h-1029',
        'position': 'sb',
        'hole_cards': ['As', 'Kd'],
        'board': ['7h', '8d', '2c'],
        'actions': [
            {'actor': 'sb', 'action': 'raise', 'amount': 300},
            {'actor': 'bb', 'action': 'call'},
            {'actor': 'bb', 'action': 'check'},
        ],
    }
    payload.update(overrides)
    return DecisionRequest.model_validate(payload)


def expect_invalid(**overrides):
    with pytest.raises(ValidationError):
        make_request(**overrides)


def test_valid_request_parses_and_converts():
    req = make_request()
    assert req.table_id == 'acr-3'
    assert req.position_internal == Players.P1
    # As = rank 12 suit 0 -> 48; Kd = rank 11 suit 2 -> 46
    assert req.hole_cards_internal == [48, 46]
    assert len(req.board_internal) == 3
    actions = req.actions_internal
    assert actions[0] == {'actor': Players.P1, 'action': 'raise', 'amount': 300}
    assert actions[1] == {'actor': Players.P2, 'action': 'call'}
    assert actions[2] == {'actor': Players.P2, 'action': 'check'}


def test_bb_position_converts_to_p2():
    assert make_request(position='bb').position_internal == Players.P2


def test_bad_card_string_rejected():
    expect_invalid(hole_cards=['As', 'Xx'])
    expect_invalid(board=['7h', '8d', '2z'])
    expect_invalid(hole_cards=['As', 'KD'])  # case-sensitive


def test_wrong_hole_card_count_rejected():
    expect_invalid(hole_cards=['As'])
    expect_invalid(hole_cards=['As', 'Kd', 'Qh'])


def test_duplicate_cards_rejected():
    expect_invalid(hole_cards=['As', 'As'])
    expect_invalid(board=['7h', '7h', '2c'])
    expect_invalid(hole_cards=['As', 'Kd'], board=['As', '8d', '2c'])


def test_raise_without_amount_rejected():
    expect_invalid(actions=[{'actor': 'sb', 'action': 'raise'}])


def test_amount_on_non_raise_rejected():
    expect_invalid(actions=[{'actor': 'sb', 'action': 'call', 'amount': 300}])


def test_unknown_fields_rejected():
    expect_invalid(extra_field=1)
    expect_invalid(actions=[{'actor': 'sb', 'action': 'call', 'note': 'hi'}])


def test_bad_position_rejected():
    expect_invalid(position='button')


def test_bad_action_and_actor_rejected():
    expect_invalid(actions=[{'actor': 'sb', 'action': 'bet', 'amount': 300}])
    expect_invalid(actions=[{'actor': 'p1', 'action': 'call'}])


def test_empty_ids_rejected():
    expect_invalid(table_id='')
    expect_invalid(hand_id='')


def test_response_omits_amount_for_non_raise():
    resp = DecisionResponse(table_id='t', hand_id='h', action='call',
                            engine='random', compute_ms=1.0, decision_index=0)
    data = resp.model_dump(exclude_none=True)
    assert 'amount' not in data
    resp2 = DecisionResponse(table_id='t', hand_id='h', action='raise',
                             amount=900, engine='random', compute_ms=1.0,
                             decision_index=0)
    assert resp2.model_dump(exclude_none=True)['amount'] == 900


def test_request_fingerprint_stable():
    req1 = make_request()
    req2 = make_request()
    assert request_fingerprint(req1) == request_fingerprint(req2)
    req3 = make_request(actions=[{'actor': 'sb', 'action': 'call'}])
    assert request_fingerprint(req1) != request_fingerprint(req3)


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS {name}')
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f'FAIL {name}: {e}')
    sys.exit(1 if failed else 0)
