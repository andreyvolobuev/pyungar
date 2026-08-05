"""Replay a full hand action history into an exact game state.

Input is the protocol-level history: chronological actions for the whole hand
with cumulative raise-TO amounts (ACPC ``rN`` semantics). Blinds are implicit.
The replay enforces NLHE heads-up rules as modeled by tree_builder/bet_sizing:
round closes when bets are equal and at least two actions were taken this
round (BB keeps the option after a limp), a new street resets the min-raise
state, and a short all-in does not reopen betting.
"""

from dataclasses import dataclass, field

from deepstack import settings
from deepstack.settings import Players

_STREET_BOARD_COUNTS = {
    settings.PREFLOP: 0,
    settings.FLOP: 3,
    settings.TURN: 4,
    settings.RIVER: 5,
}
_VALID_BOARD_COUNTS = {0, 3, 4, 5}


class ReplayError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class ReplayedState:
    street: int
    board: list = field(default_factory=list)
    bets: list = field(default_factory=lambda: [settings.small_blind, settings.big_blind])
    current_player: int = Players.P1
    num_actions_this_round: int = 0
    last_full_raise_size: int = settings.big_blind
    acted_since_last_full_raise: list = field(default_factory=lambda: [False, False])
    hand_finished: bool = False
    all_in: bool = False


def replay_hand(board: list, actions: list) -> ReplayedState:
    """Replay ``actions`` from the blinds and return the resulting state.

    Args:
        board: community cards currently visible (0/3/4/5 card ids).
        actions: chronological list of {'actor': 1|2, 'action': str,
            'amount': int (raise only)} for the whole hand.

    Raises:
        ReplayError: with .code in {'wrong_actor', 'illegal_action',
            'board_mismatch'}.
    """
    if len(board) not in _VALID_BOARD_COUNTS:
        raise ReplayError('board_mismatch',
                          f'Board must have 0/3/4/5 cards, got {len(board)}')

    state = ReplayedState(street=settings.PREFLOP, board=list(board))

    for i, item in enumerate(actions):
        if state.hand_finished:
            raise ReplayError('illegal_action',
                              f'Action #{i} after the hand finished')
        _apply_action(state, item, i)
        _maybe_close_round(state)

    _check_board(state)
    return state


def _apply_action(state: ReplayedState, item: dict, i: int):
    actor = item.get('actor')
    action = item.get('action')

    if actor != state.current_player:
        raise ReplayError(
            'wrong_actor',
            f'Action #{i}: expected player {state.current_player}, got {actor}')

    cp_idx = state.current_player - 1
    opp_idx = 1 - cp_idx

    if action == 'fold':
        state.hand_finished = True
    elif action == 'check':
        if state.bets[cp_idx] != state.bets[opp_idx]:
            raise ReplayError('illegal_action',
                              f'Action #{i}: check while facing a bet')
        state.acted_since_last_full_raise[cp_idx] = True
    elif action == 'call':
        state.bets[cp_idx] = state.bets[opp_idx]
        state.acted_since_last_full_raise[cp_idx] = True
    elif action == 'raise':
        _apply_raise(state, item, i, cp_idx, opp_idx)
    else:
        raise ReplayError('illegal_action', f'Action #{i}: unknown action {action!r}')

    if action != 'fold':
        state.num_actions_this_round += 1
        state.current_player = 3 - state.current_player


def _apply_raise(state: ReplayedState, item: dict, i: int, cp_idx: int, opp_idx: int):
    amount = item.get('amount')
    if not isinstance(amount, int) or isinstance(amount, bool):
        raise ReplayError('illegal_action',
                          f'Action #{i}: raise requires an integer amount, got {amount!r}')

    opp_bet = state.bets[opp_idx]
    if amount <= opp_bet:
        raise ReplayError(
            'illegal_action',
            f'Action #{i}: raise-to {amount} must exceed opponent bet {opp_bet}')
    if amount > settings.stack:
        raise ReplayError('illegal_action',
                          f'Action #{i}: raise-to {amount} exceeds stack {settings.stack}')

    # Betting not reopened: facing a short all-in after having already acted.
    if state.bets[cp_idx] < opp_bet and state.acted_since_last_full_raise[cp_idx]:
        raise ReplayError('illegal_action',
                          f'Action #{i}: betting was not reopened, raise is illegal')

    raise_size = amount - opp_bet
    min_raise_size = max(state.last_full_raise_size, settings.big_blind)
    if raise_size < min_raise_size and amount != settings.stack:
        raise ReplayError(
            'illegal_action',
            f'Action #{i}: raise size {raise_size} below minimum {min_raise_size} '
            f'and not all-in')

    state.bets[cp_idx] = amount
    if raise_size >= min_raise_size:
        state.last_full_raise_size = raise_size
        state.acted_since_last_full_raise = [False, False]
    state.acted_since_last_full_raise[cp_idx] = True


def _maybe_close_round(state: ReplayedState):
    if state.hand_finished:
        return
    if state.num_actions_this_round < 2:
        return
    if state.bets[0] != state.bets[1]:
        return

    if state.bets[0] >= settings.stack:
        state.all_in = True
        state.hand_finished = True
        return

    if state.street == settings.RIVER:
        state.hand_finished = True
        return

    state.street += 1
    state.current_player = Players.P2
    state.num_actions_this_round = 0
    state.last_full_raise_size = settings.big_blind
    state.acted_since_last_full_raise = [False, False]


def _check_board(state: ReplayedState):
    if state.all_in:
        return  # any valid board count is a legal runout state
    expected = _STREET_BOARD_COUNTS[state.street]
    if len(state.board) != expected:
        raise ReplayError(
            'board_mismatch',
            f'Street {state.street} expects {expected} board cards, '
            f'got {len(state.board)}')
