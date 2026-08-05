"""One hand and one match: dealing, chip accounting, rebuys.

`Hand` is a pure state machine over the shared rule engine — no networking, no
threads, no bot. `Match` sits above it and keeps the one invariant the solver
depends on: every hand is played with an effective stack of exactly
`settings.stack`. The networks normalise pots by that number and the lookahead
tree is built for that depth, so a hand played any deeper is a hand the bot was
never trained for.

Chips are therefore tracked as a bankroll that never reaches the table: it
starts at one full stack, moves by the result of every hand, and a busted seat
rebuys to a full stack. So the winner's number grows while the loser is always
back to a full stack, and the honest score lives in `human_pnl`. The table
itself is set to exactly one full stack every deal, whatever the bankrolls say
— carrying them onto the table instead would silently deepen the game past the
depth the bot was trained for as soon as both sat above a full stack.
"""

import random
import uuid

from deepstack.cards import card_tools
from deepstack.cards import evaluator
from deepstack import settings
from deepstack.settings import Players
from deepstack.services.webui import rules

_POSITION_PLAYER = {'sb': Players.P1, 'bb': Players.P2}
_OTHER_POSITION = {'sb': 'bb', 'bb': 'sb'}
_SEATS = ('human', 'bot')


class IllegalActionError(Exception):
    """The requested action is not available to that player right now."""


class Hand:
    """A single hand: two hole-card pairs, five board cards, an action list."""

    def __init__(self, hand_id: str, hand_number: int, human_position: str,
                 deck: list = None, rng: random.Random = None):
        if human_position not in _POSITION_PLAYER:
            raise ValueError(f"human_position must be 'sb' or 'bb', "
                             f'got {human_position!r}')

        self.hand_id = hand_id
        self.hand_number = hand_number
        self.human_position = human_position
        self.bot_position = _OTHER_POSITION[human_position]

        if deck is None:
            rng = rng or random.Random()
            deck = list(range(settings.card_count))
            rng.shuffle(deck)

        cards = iter(deck)
        self.human_hole = [next(cards), next(cards)]
        self.bot_hole = [next(cards), next(cards)]
        # The whole runout is dealt up front. Nothing is revealed early —
        # `board` slices this by the street the actions imply — but it keeps
        # dealing out of the action loop, where an all-in can jump three
        # streets at once.
        self.full_board = [next(cards) for _ in range(5)]

        self.actions: list = []
        self._state = rules.replay(self.full_board, self.actions)
        self._result = None

    # -- seats --------------------------------------------------------------

    def player_of(self, seat: str) -> int:
        position = self.human_position if seat == 'human' else self.bot_position
        return _POSITION_PLAYER[position]

    def seat_of(self, player: int) -> str:
        return 'human' if player == self.player_of('human') else 'bot'

    def position_of(self, seat: str) -> str:
        return self.human_position if seat == 'human' else self.bot_position

    # -- state --------------------------------------------------------------

    @property
    def state(self):
        return self._state

    @property
    def board(self) -> list:
        return rules.visible_board(self.full_board, self._state)

    @property
    def street_name(self) -> str:
        return rules.STREET_NAMES[self._state.street]

    @property
    def bets(self) -> dict:
        return {seat: self._state.bets[self.player_of(seat) - 1] for seat in _SEATS}

    @property
    def pot(self) -> int:
        return sum(self._state.bets)

    @property
    def street_bets(self) -> dict:
        """What each seat has put in *on this street*.

        The protocol counts bets cumulatively for the whole hand, which is the
        right thing to send the bot and the wrong thing to show a player: at a
        table the count restarts every street, so a 300 in front of someone on
        the flop means 300 more, not 300 total.
        """
        start = self._street_start_bets()
        return {seat: self._state.bets[self.player_of(seat) - 1] - start[self.player_of(seat) - 1]
                for seat in _SEATS}

    def _street_start_bets(self) -> list:
        if self._state.street == settings.PREFLOP:
            return [0, 0]  # the blinds are this street's first bets
        for i in range(len(self.actions) + 1):
            earlier = rules.replay(self.full_board, self.actions[:i])
            if earlier.street == self._state.street:
                return list(earlier.bets)
        return [0, 0]

    @property
    def finished(self) -> bool:
        return self._state.hand_finished

    @property
    def to_act(self):
        if self.finished:
            return None
        return self.seat_of(self._state.current_player)

    @property
    def legal(self) -> dict:
        return rules.legal_actions(self._state)

    @property
    def result(self):
        return self._result

    @property
    def bot_hole_strings(self) -> list:
        return [card_tools.card_to_string(c) for c in self.bot_hole]

    @property
    def human_hole_strings(self) -> list:
        return [card_tools.card_to_string(c) for c in self.human_hole]

    # -- actions ------------------------------------------------------------

    def apply(self, seat: str, action: str, amount: int = None):
        """Apply ``seat``'s action, or raise IllegalActionError.

        Validation is exactly `rules.legal_actions`, so the UI and the server
        can never disagree about what was offered.
        """
        if seat not in _SEATS:
            raise IllegalActionError(f'unknown seat {seat!r}')
        if self.finished:
            raise IllegalActionError('the hand is already over')
        if seat != self.to_act:
            raise IllegalActionError(f'it is {self.to_act}’s turn, not {seat}’s')

        legal = self.legal
        # "Call" with nothing to call is a check; the protocol distinguishes
        # them, the player does not.
        if action == 'call' and legal['to_call'] == 0:
            action = 'check'

        if action == 'fold':
            if not legal['can_fold']:
                raise IllegalActionError('checking is free, folding is not offered')
            amount = None
        elif action == 'check':
            if not legal['can_check']:
                raise IllegalActionError(f'cannot check facing {legal["to_call"]}')
            amount = None
        elif action == 'call':
            amount = None
        elif action == 'raise':
            if not legal['can_raise']:
                raise IllegalActionError('betting is closed, raising is not offered')
            if not isinstance(amount, int) or isinstance(amount, bool):
                raise IllegalActionError('raise needs an integer raise-to amount')
            if not legal['min_raise_to'] <= amount <= legal['max_raise_to']:
                raise IllegalActionError(
                    f'raise-to {amount} is outside '
                    f'{legal["min_raise_to"]}–{legal["max_raise_to"]}')
        else:
            raise IllegalActionError(f'unknown action {action!r}')

        item = {'actor': self.player_of(seat), 'action': action}
        if action == 'raise':
            item['amount'] = amount

        self.actions.append(item)
        self._state = rules.replay(self.full_board, self.actions)
        if self.finished:
            self._result = self._compute_result()
        return item

    # -- result -------------------------------------------------------------

    def _compute_result(self) -> dict:
        bets = self.bets
        folder = self._folded_seat()

        if folder is not None:
            winner = 'bot' if folder == 'human' else 'human'
            # A folder loses only what they had already committed.
            won = bets[folder]
            return self._result_dict(winner, 'fold', won, bets)

        board = self.board
        assert len(board) == 5, f'showdown with {len(board)} board cards'
        human_rank = evaluator.evaluate(board, self.human_hole)
        bot_rank = evaluator.evaluate(board, self.bot_hole)

        if human_rank < bot_rank:      # treys: lower is stronger
            return self._result_dict('human', 'showdown', bets['bot'], bets)
        if bot_rank < human_rank:
            return self._result_dict('bot', 'showdown', bets['human'], bets)
        return self._result_dict(None, 'showdown', 0, bets)

    def _result_dict(self, winner, reason: str, won: int, bets: dict) -> dict:
        if winner is None:
            delta = {'human': 0, 'bot': 0}
        else:
            loser = 'bot' if winner == 'human' else 'human'
            delta = {winner: won, loser: -won}
        return {
            'winner': winner,
            'reason': reason,
            'pot': self.pot,
            'delta': delta,
            'board': [card_tools.card_to_string(c) for c in self.board],
            'human_hole': self.human_hole_strings,
            # A fold buys the right not to show. Peeking is a deliberate act,
            # so it stays behind /api/peek rather than being handed over here.
            'bot_hole': self.bot_hole_strings if reason == 'showdown' else None,
        }

    def _folded_seat(self):
        if not self.actions or self.actions[-1]['action'] != 'fold':
            return None
        return self.seat_of(self.actions[-1]['actor'])

    # -- serialisation ------------------------------------------------------

    def action_log(self) -> list:
        """The action list as the UI shows it, annotated with street."""
        log = []
        replayed = rules.replay(self.full_board, [])
        for i, item in enumerate(self.actions):
            street = rules.STREET_NAMES[replayed.street]
            replayed = rules.replay(self.full_board, self.actions[:i + 1])
            log.append({
                'seat': self.seat_of(item['actor']),
                'position': self.position_of(self.seat_of(item['actor'])),
                'street': street,
                'action': item['action'],
                'amount': item.get('amount'),
            })
        return log

    def public_view(self) -> dict:
        """Everything the browser may know. Bot cards only once they are open."""
        bets = self.bets
        street_bets = self.street_bets
        # Only a showdown opens the bot's cards. Anything else is a peek.
        revealed = bool(self._result and self._result['reason'] == 'showdown')
        view = {
            'hand_id': self.hand_id,
            'hand_number': self.hand_number,
            'street': self.street_name,
            'board': [card_tools.card_to_string(c) for c in self.board],
            'pot': self.pot,
            'to_act': self.to_act,
            'finished': self.finished,
            'actions': self.action_log(),
            'result': self._result,
            'human': {
                'position': self.human_position,
                'hole': self.human_hole_strings,
                'bet': street_bets['human'],       # in front of them, this street
                'committed': bets['human'],        # cumulative, for the hand
            },
            'bot': {
                'position': self.bot_position,
                'hole': self.bot_hole_strings if revealed else None,
                'bet': street_bets['bot'],
                'committed': bets['bot'],
            },
        }
        view['legal'] = None if self.finished else self.legal
        return view


class Match:
    """A series of hands: bankrolls, alternating dealer, running P&L."""

    def __init__(self, rng: random.Random = None, match_id: str = None):
        self.match_id = match_id or uuid.uuid4().hex[:8]
        self.rng = rng or random.Random()
        self.stacks = {seat: settings.stack for seat in _SEATS}
        self.hands_played = 0
        self.human_pnl = 0
        self.current_hand = None

    def new_hand(self) -> Hand:
        if self.current_hand is not None:
            raise ValueError('a hand is already in progress')

        human_position = 'sb' if self.hands_played % 2 == 0 else 'bb'
        hand = Hand(hand_id=f'{self.match_id}-{self.hands_played}',
                    hand_number=self.hands_played,
                    human_position=human_position,
                    rng=self.rng)
        self.current_hand = hand
        return hand

    def finish_hand(self, hand: Hand):
        """Settle ``hand`` into the bankrolls. The table is re-set on the deal."""
        if not hand.finished:
            raise ValueError('the hand is not over yet')
        if self.current_hand is not hand:
            raise ValueError('that hand is not the live one')

        delta = hand.result['delta']
        for seat in _SEATS:
            self.stacks[seat] += delta[seat]
        self.human_pnl += delta['human']
        self.hands_played += 1
        self.current_hand = None

        # Rebuy: a busted seat sits back down with a full stack. Without it a
        # bankroll goes negative and the table shows someone playing with less
        # than nothing. The true score lives in human_pnl, which rebuys never
        # touch.
        for seat in _SEATS:
            if self.stacks[seat] < settings.stack:
                self.stacks[seat] = settings.stack

    def abandon_hand(self, hand: Hand):
        """Void ``hand`` without moving chips — used when the bot gives up."""
        if self.current_hand is not hand:
            raise ValueError('that hand is not the live one')
        self.current_hand = None

    def public_view(self) -> dict:
        hands = self.hands_played
        mbb = (self.human_pnl / (hands * settings.big_blind) * 1000) if hands else 0.0
        return {
            'match_id': self.match_id,
            'hands_played': hands,
            'stacks': dict(self.stacks),   # bankroll: a full stack plus results
            'in_play': settings.stack,     # what the hand is actually played for
            'human_pnl': self.human_pnl,
            'human_mbb_per_hand': round(mbb, 1),
            'starting_stack': settings.stack,
            'small_blind': settings.small_blind,
            'big_blind': settings.big_blind,
        }
