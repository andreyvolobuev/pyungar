"""RandomEngine emits only legal actions (M3)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

from deepstack import settings
from deepstack.settings import Players
from deepstack.services.bot.hand_replay import replay_hand
from deepstack.services.bot.engines import RandomEngine, state_to_node
from deepstack.solver.bet_sizing import BetSizing

BOARD_BY_STREET = {
    settings.PREFLOP: [],
    settings.FLOP: [0, 4, 8],
    settings.TURN: [0, 4, 8, 12],
    settings.RIVER: [0, 4, 8, 12, 16],
}


def legal_raise_amounts(state):
    node = state_to_node(state)
    bets = BetSizing().get_possible_bets(node)
    cp_idx = state.current_player - 1
    return {int(round(float(row[cp_idx]))) for row in bets}


def play_random_match(seed1, seed2, hands=30):
    """Two RandomEngines play full hands; every action is validated."""
    histories = []
    for hand_no in range(hands):
        engines = {Players.P1: RandomEngine(seed=seed1 + hand_no),
                   Players.P2: RandomEngine(seed=seed2 + hand_no)}
        for pos, eng in engines.items():
            eng.start_new_hand(pos, [48, 46] if pos == Players.P1 else [44, 42])

        history = []
        for _ in range(200):
            state = replay_hand(BOARD_BY_STREET[current_street(history)], history)
            if state.hand_finished:
                break
            action = engines[state.current_player].act(state)

            cp_idx = state.current_player - 1
            facing_bet = state.bets[cp_idx] < state.bets[1 - cp_idx]
            assert action['action'] in ('fold', 'call', 'raise'), action
            if action['action'] == 'fold':
                assert facing_bet, 'folded with no bet to face'
            if action['action'] == 'raise':
                assert action['amount'] in legal_raise_amounts(state), (
                    f"raise-to {action['amount']} not in legal set")

            item = {'actor': state.current_player, 'action': action['action']}
            if action['action'] == 'raise':
                item['amount'] = action['amount']
            elif action['action'] == 'call' and not facing_bet:
                item['action'] = 'check'
            history.append(item)
            # Re-replay from scratch: raises ReplayError if the engine was illegal.
            replay_hand(BOARD_BY_STREET[current_street(history)], history)
        else:
            raise AssertionError('hand did not finish in 200 actions')
        histories.append(history)
    return histories


def current_street(history):
    """Street implied by a (valid) history: replay against each candidate
    board and pick the one that validates."""
    for street, board in BOARD_BY_STREET.items():
        try:
            replay_hand(board, history)
            return street
        except Exception:
            continue
    raise AssertionError(f'no consistent street for history {history}')


def test_random_engine_always_legal():
    play_random_match(seed1=100, seed2=200, hands=30)


def test_random_engine_deterministic():
    h1 = play_random_match(seed1=7, seed2=13, hands=5)
    h2 = play_random_match(seed1=7, seed2=13, hands=5)
    assert h1 == h2


def test_random_engine_name():
    assert RandomEngine(seed=1).name == 'random'


if __name__ == '__main__':
    test_random_engine_always_legal()
    test_random_engine_deterministic()
    test_random_engine_name()
    print('OK')
