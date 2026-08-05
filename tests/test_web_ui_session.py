"""TableSession: turn handoff, the thinking window, and failure handling.

The bot answers on a worker thread, so these tests drive a fake bot that can be
made instant or held open, and assert on the state the browser would poll.
"""

import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack import settings
from deepstack.services.webui.bot_client import BotError
from deepstack.services.webui.session import (AWAITING_HUMAN, BOT_THINKING, ERROR, HAND_OVER,
                            IDLE, SessionError, TableSession)


class FakeBot:
    """Answers with a scripted action; can be held open to simulate a solve."""

    def __init__(self, action='call', amount=None, error=None):
        self.action = action
        self.amount = amount
        self.error = error
        self.calls = []
        self.gate = None          # set to an Event to hold answers
        self.entered = threading.Event()

    def decide(self, table_id, hand):
        self.calls.append({'table_id': table_id, 'hand_id': hand.hand_id,
                           'actions': list(hand.actions)})
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(5)
        if self.error is not None:
            raise self.error
        return {
            'action': self.action,
            'amount': self.amount,
            'request': {'stub': True},
            'response': {'action': self.action, 'amount': self.amount,
                         'engine': 'fake', 'compute_ms': 12.5, 'queue_ms': 0.0,
                         'decision_index': len(self.calls) - 1},
        }


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def settle(session):
    assert wait_for(lambda: session.status() != BOT_THINKING), 'bot never answered'


# ---------------------------------------------------------------------------
# Turn handoff
# ---------------------------------------------------------------------------

def test_a_fresh_session_is_idle():
    session = TableSession(FakeBot())
    snapshot = session.snapshot()
    assert snapshot['status'] == IDLE
    assert snapshot['hand'] is None
    assert snapshot['match']['hands_played'] == 0


def test_first_hand_puts_the_human_on_turn_as_sb():
    bot = FakeBot()
    session = TableSession(bot)
    session.next_hand()
    settle(session)
    snapshot = session.snapshot()
    assert snapshot['status'] == AWAITING_HUMAN
    assert snapshot['hand']['human']['position'] == 'sb'
    assert bot.calls == [], 'the bot is BB and should not have been asked yet'


def test_second_hand_swaps_the_button_and_the_bot_acts_first():
    bot = FakeBot(action='call')
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)
    session.next_hand()
    settle(session)

    snapshot = session.snapshot()
    assert snapshot['hand']['human']['position'] == 'bb'
    assert len(bot.calls) == 1, 'bot is SB and must have been asked'
    assert snapshot['status'] == AWAITING_HUMAN
    assert snapshot['hand']['actions'][0]['seat'] == 'bot'


def test_bot_keeps_acting_until_the_human_is_on_turn():
    # Human is SB and limps. The bot checks the option (decision 1), which
    # closes preflop; as the BB it is also first to act on the flop (decision
    # 2). One human action, two bot decisions, no human turn in between.
    bot = FakeBot(action='call')
    session = TableSession(bot)
    session.next_hand()
    settle(session)
    session.act('call')
    settle(session)

    snapshot = session.snapshot()
    assert snapshot['hand']['street'] == 'flop'
    assert snapshot['status'] == AWAITING_HUMAN
    assert len(bot.calls) == 2


def test_version_moves_on_every_change():
    session = TableSession(FakeBot())
    before = session.snapshot()['version']
    session.next_hand()
    settle(session)
    assert session.snapshot()['version'] > before


# ---------------------------------------------------------------------------
# The thinking window
# ---------------------------------------------------------------------------

def test_human_cannot_act_while_the_bot_thinks():
    bot = FakeBot()
    bot.gate = threading.Event()
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)
    session.next_hand()                       # bot is SB: starts thinking

    assert wait_for(lambda: session.status() == BOT_THINKING)
    assert session.snapshot()['thinking_ms'] is not None
    with pytest.raises(SessionError) as exc:
        session.act('call')
    assert exc.value.code == 'bot_thinking'

    bot.gate.set()
    settle(session)
    assert session.status() == AWAITING_HUMAN


def test_dealing_a_hand_while_the_bot_thinks_is_refused():
    bot = FakeBot()
    bot.gate = threading.Event()
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)
    session.next_hand()
    assert wait_for(lambda: session.status() == BOT_THINKING)

    with pytest.raises(SessionError) as exc:
        session.next_hand()
    assert exc.value.code == 'bot_thinking'
    bot.gate.set()
    settle(session)


# ---------------------------------------------------------------------------
# Human action validation
# ---------------------------------------------------------------------------

def test_stale_action_sequence_is_rejected():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    with pytest.raises(SessionError) as exc:
        session.act('call', seq=7)
    assert exc.value.code == 'stale_action'


def test_correct_action_sequence_is_accepted():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    seq = session.snapshot()['hand']['action_seq']
    session.act('call', seq=seq)
    settle(session)
    assert session.snapshot()['hand']['action_seq'] > seq


def test_illegal_action_is_a_400_and_changes_nothing():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    before = session.snapshot()['hand']['action_seq']
    with pytest.raises(SessionError) as exc:
        session.act('raise', 150)     # below the minimum raise-to
    assert exc.value.code == 'illegal_action'
    assert exc.value.status == 400
    assert session.snapshot()['hand']['action_seq'] == before


def test_acting_without_a_hand_is_refused():
    session = TableSession(FakeBot())
    with pytest.raises(SessionError) as exc:
        session.act('call')
    assert exc.value.code == 'no_hand'


# ---------------------------------------------------------------------------
# Hand completion and chips
# ---------------------------------------------------------------------------

def test_finished_hand_is_settled_when_the_next_one_is_dealt():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    session.act('fold')
    settle(session)

    assert session.status() == HAND_OVER
    assert session.snapshot()['match']['hands_played'] == 0, 'not settled yet'
    assert session.snapshot()['hand']['result']['winner'] == 'bot'

    session.next_hand()
    settle(session)
    match = session.snapshot()['match']
    assert match['hands_played'] == 1
    assert match['human_pnl'] == -settings.small_blind


def test_a_fold_leaves_the_bot_hand_hidden():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    assert session.snapshot()['hand']['bot']['hole'] is None
    session.act('fold')
    settle(session)
    assert session.snapshot()['hand']['bot']['hole'] is None, \
        'a fold is not a showdown'
    assert session.peek()['hole'], 'peek still works on request'


def test_peek_shows_the_bot_hand_mid_deal():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    peeked = session.peek()
    assert len(peeked['hole']) == 2
    assert peeked['hand_id'] == session.snapshot()['hand']['hand_id']


def test_peek_without_a_hand_is_a_404():
    session = TableSession(FakeBot())
    with pytest.raises(SessionError) as exc:
        session.peek()
    assert exc.value.status == 404


# ---------------------------------------------------------------------------
# Debug trail
# ---------------------------------------------------------------------------

def test_each_bot_decision_is_recorded_with_its_raw_exchange():
    bot = FakeBot(action='call')
    session = TableSession(bot)
    session.next_hand()
    settle(session)
    session.act('call')
    settle(session)

    debug = session.snapshot()['debug']
    assert len(debug) == 2, 'the BB checks the option, then opens the flop'
    entry = debug[0]
    assert entry['action'] == 'call'
    assert entry['engine'] == 'fake'
    assert entry['compute_ms'] == 12.5
    assert entry['request'] == {'stub': True}
    # The street a decision is filed under is the one it was made on, not the
    # one the table moved to because of it.
    assert [e['street'] for e in debug] == ['preflop', 'flop']


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------

def test_unreachable_bot_puts_the_hand_in_a_retryable_error():
    bot = FakeBot(error=BotError('unreachable', 'bot is down'))
    session = TableSession(bot)
    session.next_hand()
    settle(session)
    session.act('fold')          # human is SB; fold ends it without the bot
    settle(session)
    session.next_hand()          # human is BB: the bot must answer, and fails

    assert wait_for(lambda: session.status() == ERROR)
    error = session.snapshot()['error']
    assert error['code'] == 'unreachable'
    assert error['retryable'] is True


def test_retry_resumes_a_transient_failure():
    bot = FakeBot(error=BotError('unreachable', 'bot is down'))
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)
    session.next_hand()
    assert wait_for(lambda: session.status() == ERROR)

    bot.error = None             # service came back
    session.retry()
    settle(session)
    assert session.status() == AWAITING_HUMAN


def test_desync_is_not_retryable_and_the_hand_is_voided_without_chip_movement():
    bot = FakeBot(error=BotError('history_desync', 'out of sync', status=409))
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)

    session.next_hand()          # settles hand 1, then hand 2 fails on the bot
    assert wait_for(lambda: session.status() == ERROR)
    stacks_before = dict(session.snapshot()['match']['stacks'])
    assert session.snapshot()['error']['retryable'] is False
    with pytest.raises(SessionError):
        session.retry()

    bot.error = None             # whatever broke the session got fixed
    session.next_hand()          # abandons the failed hand and deals a new one
    settle(session)
    assert session.snapshot()['match']['stacks'] == stacks_before, \
        'a voided hand must not move chips'
    assert session.snapshot()['match']['hands_played'] == 1, \
        'a voided hand does not count, so the button does not rotate'
    assert session.status() == AWAITING_HUMAN


def test_a_bot_answer_we_cannot_apply_fails_loudly():
    # 150 is below the minimum raise-to; a bot that answers this is broken and
    # the UI must say so rather than quietly mangle the history.
    bot = FakeBot(action='raise', amount=150)
    session = TableSession(bot)
    session.next_hand()
    session.act('fold')
    settle(session)
    session.next_hand()

    assert wait_for(lambda: session.status() == ERROR)
    error = session.snapshot()['error']
    assert error['code'] == 'bot_illegal_action'
    assert error['retryable'] is False


def test_new_match_resets_everything():
    session = TableSession(FakeBot())
    session.next_hand()
    settle(session)
    session.act('fold')
    settle(session)
    session.next_hand()
    settle(session)

    old_table = session.table_id
    session.new_match()
    snapshot = session.snapshot()
    assert snapshot['status'] == IDLE
    assert snapshot['match']['hands_played'] == 0
    assert snapshot['match']['human_pnl'] == 0
    assert session.table_id != old_table, 'a new match needs a fresh bot session'
