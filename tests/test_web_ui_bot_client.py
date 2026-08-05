"""The UI talks to the bot over its ordinary public protocol.

The request we build has to satisfy `bot_service.schemas.DecisionRequest` and
`replay_hand` — the two gates on the bot's side. A test that only checks our
own JSON shape would pass while the real bot rejects every hand, so these
assert against the bot's own validators.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import httpx
import pytest

from deepstack import settings
from deepstack.services.bot.hand_replay import replay_hand
from deepstack.services.bot.schemas import DecisionRequest
from deepstack.services.webui.bot_client import BotClient, BotError, build_request
from deepstack.services.webui.game import Hand


def make_hand(human_position='sb'):
    from deepstack.cards import card_tools
    cards = ['As', 'Ad', 'Kh', 'Kc', '2s', '7h', 'Tc', '3d', '9c']
    return Hand(hand_id='m1-0', hand_number=0, human_position=human_position,
                deck=[card_tools.string_to_card(x) for x in cards])


def stub(handler):
    return BotClient('http://bot.test', transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------

def test_request_targets_the_bot_seat():
    hand = make_hand(human_position='sb')  # bot is BB
    payload = build_request('t1', hand)
    assert payload['position'] == 'bb'
    assert payload['hole_cards'] == ['Kh', 'Kc']
    assert payload['hand_id'] == 'm1-0'
    assert payload['board'] == []
    assert payload['actions'] == []


def test_request_uses_seat_labels_and_raise_to_amounts():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'raise', 300)
    payload = build_request('t1', hand)
    assert payload['actions'] == [{'actor': 'sb', 'action': 'raise', 'amount': 300}]


def test_request_carries_the_visible_board_only():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'call')
    hand.apply('bot', 'check')
    payload = build_request('t1', hand)
    assert payload['board'] == ['2s', '7h', 'Tc']
    assert payload['actions'] == [
        {'actor': 'sb', 'action': 'call'},
        {'actor': 'bb', 'action': 'check'},
    ]


@pytest.mark.parametrize('script', [
    [],
    [('human', 'call', None)],
    [('human', 'raise', 300)],
    [('human', 'raise', 300), ('bot', 'raise', 900)],
    [('human', 'call', None), ('bot', 'check', None)],
    [('human', 'call', None), ('bot', 'check', None), ('bot', 'raise', 400)],
    [('human', 'raise', settings.stack)],
])
def test_built_request_passes_the_bots_own_validators(script):
    hand = make_hand(human_position='sb')
    for seat, action, amount in script:
        if hand.to_act != seat or hand.finished:
            pytest.skip('script does not apply to this line')
        hand.apply(seat, action, amount)
    if hand.finished:
        pytest.skip('no decision to ask for')

    payload = build_request('t1', hand)
    parsed = DecisionRequest(**payload)          # pydantic schema gate
    state = replay_hand(parsed.board_internal, parsed.actions_internal)
    assert not state.hand_finished
    # And it must actually be the bot's turn, or the service answers 'not_our_turn'.
    if hand.to_act == 'bot':
        assert state.current_player == parsed.position_internal


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def test_decide_returns_action_and_the_raw_exchange():
    def handler(request):
        assert request.url.path == '/v1/decision'
        body = json.loads(request.content)
        assert body['position'] == 'bb'
        return httpx.Response(200, json={
            'table_id': 't1', 'hand_id': 'm1-0', 'action': 'raise',
            'amount': 700, 'engine': 'deepstack', 'compute_ms': 1234.5,
            'queue_ms': 0.0, 'decision_index': 0,
        })

    hand = make_hand()
    hand.apply('human', 'raise', 300)
    answer = stub(handler).decide('t1', hand)

    assert answer['action'] == 'raise'
    assert answer['amount'] == 700
    assert answer['response']['compute_ms'] == 1234.5
    assert answer['request']['hole_cards'] == ['Kh', 'Kc']


def test_service_errors_keep_their_code():
    def handler(request):
        return httpx.Response(409, json={'error': {
            'code': 'history_desync', 'message': 'nope'}})

    with pytest.raises(BotError) as exc:
        stub(handler).decide('t1', make_hand())
    assert exc.value.code == 'history_desync'
    assert exc.value.status == 409
    assert exc.value.fatal_for_hand


def test_unreachable_service_is_reported_as_such_and_is_retryable():
    def handler(request):
        raise httpx.ConnectError('refused')

    with pytest.raises(BotError) as exc:
        stub(handler).decide('t1', make_hand())
    assert exc.value.code == 'unreachable'
    assert not exc.value.fatal_for_hand


def test_non_json_error_body_still_raises_bot_error():
    def handler(request):
        return httpx.Response(500, text='boom')

    with pytest.raises(BotError) as exc:
        stub(handler).decide('t1', make_hand())
    assert exc.value.code == 'http_error'
    assert exc.value.status == 500


def test_nonsense_action_is_rejected():
    def handler(request):
        return httpx.Response(200, json={'action': 'shove'})

    with pytest.raises(BotError) as exc:
        stub(handler).decide('t1', make_hand())
    assert exc.value.code == 'bad_response'
