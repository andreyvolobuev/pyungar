"""NLHE rules for the UI — delegated to the engine the bot itself uses.

`bot_service.hand_replay.replay_hand` is the authority: it is how the bot
interprets the history we send it. Re-implementing the rules here would create
a second source of truth, and every disagreement would surface as a
`history_desync` mid-hand. So this module only adds the two things the UI
needs on top of the replay: which board cards are visible, and which actions
the player may take next.
"""

from deepstack import settings
from deepstack.services.bot.hand_replay import ReplayError, replay_hand

_STREET_BOARD_COUNT = {
    settings.PREFLOP: 0,
    settings.FLOP: 3,
    settings.TURN: 4,
    settings.RIVER: 5,
}
_BOARD_COUNTS = (0, 3, 4, 5)

STREET_NAMES = {
    settings.PREFLOP: 'preflop',
    settings.FLOP: 'flop',
    settings.TURN: 'turn',
    settings.RIVER: 'river',
}


def replay(full_board: list, actions: list):
    """Replay ``actions`` and return the authoritative state.

    ``replay_hand`` wants a board whose size already matches the street the
    actions imply, but the street is exactly what we are trying to learn. The
    two are untangled by trying each legal board size: for a live hand only the
    correct one survives ``_check_board``, and for an all-in the check is
    skipped entirely (the runout is handled by :func:`visible_board`).

    Args:
        full_board: all five community cards, dealt up front.
        actions: protocol history — {'actor', 'action', 'amount'} items.

    Raises:
        ReplayError: for any history the bot would also reject.
    """
    mismatch = None
    for count in _BOARD_COUNTS:
        try:
            return replay_hand(full_board[:count], actions)
        except ReplayError as exc:
            if exc.code != 'board_mismatch':
                raise
            mismatch = exc
    raise mismatch


def visible_board(full_board: list, state) -> list:
    """Community cards the players can see in ``state``."""
    if state.all_in:
        return list(full_board)  # betting is closed: run it out
    return list(full_board[:_STREET_BOARD_COUNT[state.street]])


def legal_actions(state) -> dict:
    """What the player to act may legally do.

    The bounds mirror ``hand_replay._apply_raise`` exactly, so anything this
    advertises is accepted by the bot. Folding is reported as unavailable when
    checking is free: it is strictly dominated, and offering it only invites
    misclicks.
    """
    if state.hand_finished:
        raise ValueError('the hand is over, nobody acts')

    me = state.current_player - 1
    opponent = 1 - me
    my_bet = state.bets[me]
    opponent_bet = state.bets[opponent]
    to_call = opponent_bet - my_bet

    # Facing a short all-in after having already acted: betting is not reopened.
    reopened = not (my_bet < opponent_bet and state.acted_since_last_full_raise[me])
    can_raise = reopened and opponent_bet < settings.stack

    min_raise_size = max(state.last_full_raise_size, settings.big_blind)
    # A raise below the minimum increment is legal only as an all-in, which
    # collapses the two cases into a single closed interval.
    min_raise_to = min(opponent_bet + min_raise_size, settings.stack)

    return {
        'can_fold': to_call > 0,
        'can_check': to_call == 0,
        'can_call': True,
        'to_call': to_call,
        'can_raise': can_raise,
        'min_raise_to': min_raise_to if can_raise else None,
        'max_raise_to': settings.stack if can_raise else None,
    }
