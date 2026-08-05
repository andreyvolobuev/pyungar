"""Hand and Match: dealing, showdown, chip accounting, bankrolls.

The invariant that matters most: every hand is played with an effective stack
of exactly settings.stack. The solver's tree and the networks' pot
normalisation are built for that number, so a hand played at any other depth
would be a hand the bot is not trained for. The bankroll is a separate running
total — a full stack plus every result so far — and never reaches the table.

Anything asserting on a showdown result seeds its own RNG: an unseeded deck can
produce a split pot, which has no winner and no loser to assert about.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

import pytest

from deepstack import settings
from deepstack.services.webui.game import Hand, IllegalActionError, Match

SB = settings.small_blind
BB = settings.big_blind
STACK = settings.stack


def c(s):
    from deepstack.cards import card_tools
    return card_tools.string_to_card(s)


def make_hand(human_position='sb', human=('As', 'Ad'), bot=('Kh', 'Kc'),
              board=('2s', '7h', 'Tc', '3d', '9c'), hand_number=0):
    deck = [c(x) for x in human] + [c(x) for x in bot] + [c(x) for x in board]
    return Hand(hand_id='h0', hand_number=hand_number,
                human_position=human_position, deck=deck)


# ---------------------------------------------------------------------------
# Dealing and turn order
# ---------------------------------------------------------------------------

def test_human_as_sb_acts_first_preflop():
    hand = make_hand(human_position='sb')
    assert hand.to_act == 'human'
    assert hand.bets['human'] == SB
    assert hand.bets['bot'] == BB
    assert hand.pot == SB + BB
    assert hand.board == []


def test_human_as_bb_means_bot_acts_first_preflop():
    hand = make_hand(human_position='bb')
    assert hand.to_act == 'bot'
    assert hand.bets['human'] == BB
    assert hand.bets['bot'] == SB


def test_postflop_the_bb_acts_first():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'call')
    hand.apply('bot', 'check')
    assert hand.street_name == 'flop'
    assert len(hand.board) == 3
    assert hand.to_act == 'bot'  # bot is BB


def test_acting_out_of_turn_is_rejected():
    hand = make_hand(human_position='sb')
    with pytest.raises(IllegalActionError):
        hand.apply('bot', 'call')


def test_illegal_raise_size_is_rejected_and_state_is_unchanged():
    hand = make_hand(human_position='sb')
    before = list(hand.actions)
    with pytest.raises(IllegalActionError):
        hand.apply('human', 'raise', 150)  # below min raise-to of 200
    assert hand.actions == before
    assert hand.to_act == 'human'


def test_check_is_rejected_when_facing_a_bet():
    hand = make_hand(human_position='sb')
    with pytest.raises(IllegalActionError):
        hand.apply('human', 'check')


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def test_fold_awards_the_pot_and_only_risks_what_was_in():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'fold')
    assert hand.finished
    result = hand.result
    assert result['winner'] == 'bot'
    assert result['reason'] == 'fold'
    assert result['delta']['human'] == -SB
    assert result['delta']['bot'] == SB


def test_showdown_awards_the_better_hand():
    # Aces beat kings on a blank board.
    hand = make_hand(human_position='sb', human=('As', 'Ad'), bot=('Kh', 'Kc'),
                     board=('2s', '7h', 'Tc', '3d', '9c'))
    hand.apply('human', 'call')
    hand.apply('bot', 'check')
    for _ in range(3):
        hand.apply('bot', 'check')
        hand.apply('human', 'check')
    assert hand.finished
    result = hand.result
    assert result['winner'] == 'human'
    assert result['reason'] == 'showdown'
    assert result['delta']['human'] == BB
    assert result['delta']['bot'] == -BB


def test_split_pot_returns_the_bets():
    # Both play the board: a royal-flush-proof straight on board beats both.
    hand = make_hand(human_position='sb', human=('2h', '3h'), bot=('2d', '3d'),
                     board=('As', 'Ks', 'Qs', 'Jh', 'Tc'))
    hand.apply('human', 'call')
    hand.apply('bot', 'check')
    for _ in range(3):
        hand.apply('bot', 'check')
        hand.apply('human', 'check')
    result = hand.result
    assert result['winner'] is None
    assert result['delta'] == {'human': 0, 'bot': 0}


def test_preflop_all_in_runs_out_the_full_board():
    hand = make_hand(human_position='sb', human=('As', 'Ad'), bot=('Kh', 'Kc'))
    hand.apply('human', 'raise', STACK)
    hand.apply('bot', 'call')
    assert hand.finished
    assert len(hand.board) == 5
    assert hand.result['winner'] == 'human'
    assert hand.result['delta']['human'] == STACK


def test_a_fold_does_not_show_the_bot_hand():
    # Winning without a showdown buys the right not to show. Seeing the cards
    # stays a deliberate act through peek, never something handed over.
    hand = make_hand(human_position='sb')
    assert hand.public_view()['bot']['hole'] is None
    hand.apply('human', 'fold')
    assert hand.public_view()['bot']['hole'] is None
    assert hand.result['bot_hole'] is None


def test_a_showdown_shows_the_bot_hand():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'call')
    hand.apply('bot', 'check')
    for _ in range(3):
        hand.apply('bot', 'check')
        hand.apply('human', 'check')
    assert hand.public_view()['bot']['hole'] == ['Kh', 'Kc']
    assert hand.result['bot_hole'] == ['Kh', 'Kc']


# ---------------------------------------------------------------------------
# Bets are cumulative in the protocol and per-street at the table
# ---------------------------------------------------------------------------

def test_a_flop_bet_is_reported_as_a_flop_bet():
    # Regression: the protocol counts raise-to cumulatively for the whole hand.
    # Showing that raw made a 100 limp plus a 300 flop bet read as "bot bet
    # 400", and a player already matched at 400 saw "Check" while believing a
    # bet was standing.
    hand = make_hand(human_position='sb')
    hand.apply('human', 'call')      # limp to 100
    hand.apply('bot', 'check')       # flop; bot is BB and acts first
    hand.apply('bot', 'raise', 400)  # cumulative 400 = a 300 bet on the flop

    view = hand.public_view()
    assert view['bot']['bet'] == 300, 'shown in front of the bot on this street'
    assert view['bot']['committed'] == 400, 'cumulative, for the protocol'
    assert view['human']['bet'] == 0
    assert view['human']['committed'] == 100
    assert view['pot'] == 500

    legal = hand.legal
    assert legal['to_call'] == 300
    assert legal['can_check'] is False, 'there is a bet standing'
    assert legal['can_fold'] is True


def test_preflop_blinds_count_as_this_street():
    hand = make_hand(human_position='sb')
    view = hand.public_view()
    assert view['human']['bet'] == SB
    assert view['bot']['bet'] == BB


def test_street_bets_reset_on_every_new_street():
    hand = make_hand(human_position='sb')
    hand.apply('human', 'raise', 300)
    hand.apply('bot', 'call')        # both at 300, flop
    view = hand.public_view()
    assert view['street'] == 'flop'
    assert view['human']['bet'] == 0
    assert view['bot']['bet'] == 0
    assert view['human']['committed'] == 300
    assert view['pot'] == 600


def test_peek_reveals_bot_cards_mid_hand():
    hand = make_hand(human_position='sb')
    assert hand.bot_hole_strings == ['Kh', 'Kc']


# ---------------------------------------------------------------------------
# Match: stacks, rebuys, dealer alternation
# ---------------------------------------------------------------------------

def test_match_starts_even():
    match = Match()
    assert match.stacks == {'human': STACK, 'bot': STACK}
    assert match.hands_played == 0
    assert match.human_pnl == 0


def test_dealer_alternates_every_hand():
    match = Match()
    positions = []
    for _ in range(4):
        hand = match.new_hand()
        positions.append(hand.human_position)
        hand.apply(hand.to_act, 'fold')
        match.finish_hand(hand)
    assert positions == ['sb', 'bb', 'sb', 'bb']


def test_the_bankroll_is_a_full_stack_plus_what_you_won():
    match = Match(rng=random.Random(11))
    hand = match.new_hand()  # human is SB
    hand.apply('human', 'raise', STACK)
    hand.apply('bot', 'call')
    winner = hand.result['winner']
    match.finish_hand(hand)

    if winner is None:
        assert match.stacks == {'human': STACK, 'bot': STACK}
    else:
        loser = 'bot' if winner == 'human' else 'human'
        assert match.stacks[winner] == 2 * STACK
        assert match.stacks[loser] == STACK, 'a busted seat rebuys, never goes negative'


def test_effective_stack_stays_a_full_stack_however_the_bankrolls_move():
    # Regression: capping only the loser is not enough. Once both bankrolls sit
    # above a full stack, nobody is short and the table would silently deepen —
    # putting the bot in a tree it was never trained on.
    match = Match(rng=random.Random(3))
    for _ in range(12):
        hand = match.new_hand()
        assert hand.legal['max_raise_to'] == STACK, 'table deeper than a stack'
        hand.apply(hand.to_act, 'raise', STACK)
        hand.apply(hand.to_act, 'call')
        assert hand.pot == 2 * STACK
        match.finish_hand(hand)
        assert min(match.stacks.values()) >= STACK, 'no seat is ever short'


def test_both_bankrolls_above_a_full_stack_do_not_deepen_the_table():
    match = Match()
    match.stacks = {'human': 3 * STACK, 'bot': 2 * STACK}
    hand = match.new_hand()
    assert hand.legal['max_raise_to'] == STACK
    hand.apply(hand.to_act, 'raise', STACK)
    hand.apply(hand.to_act, 'call')
    assert hand.pot == 2 * STACK


def test_a_loss_rebuys_while_the_running_total_keeps_the_truth():
    match = Match()
    hand = match.new_hand()
    hand.apply('human', 'fold')
    match.finish_hand(hand)
    assert match.human_pnl == -SB, 'the score remembers the loss'
    assert match.stacks['human'] == STACK, 'rebought to a full stack'
    assert match.stacks['bot'] == STACK + SB, 'the winner keeps the surplus'


def test_a_winning_bankroll_shows_the_winnings():
    match = Match()
    hand = match.new_hand()
    hand.apply('human', 'raise', 300)
    hand.apply('bot', 'fold')
    match.finish_hand(hand)
    assert match.human_pnl == BB
    assert match.stacks['human'] == STACK + BB, 'a full stack plus what you won'


def test_finishing_an_unfinished_hand_is_refused():
    match = Match()
    hand = match.new_hand()
    with pytest.raises(ValueError):
        match.finish_hand(hand)


def test_new_hand_while_one_is_live_is_refused():
    match = Match()
    match.new_hand()
    with pytest.raises(ValueError):
        match.new_hand()


def test_every_hand_deals_distinct_cards():
    match = Match()
    for _ in range(20):
        hand = match.new_hand()
        cards = hand.human_hole + hand.bot_hole + hand.full_board
        assert len(set(cards)) == 9
        hand.apply(hand.to_act, 'fold')
        match.finish_hand(hand)
