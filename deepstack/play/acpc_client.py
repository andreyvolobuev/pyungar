"""ACPC protocol client for connecting DeepStack to an ACPC dealer server.

Protocol: http://www.computerpokercompetition.org/downloads/documents/protocols/protocol.pdf

Message format:
    MATCHSTATE:position:hand_number:betting_actions:cards

Actions per street separated by '/'.
Cards: hand_seat0|hand_seat1/flop/turn/river

Action characters:
    f = fold, c = call/check, rN = raise to N total chips

Usage:
    python acpc_client.py --server localhost --port 48777
"""

import re
import socket
import argparse
import torch

from deepstack import settings
from deepstack.settings import Players, Actions
from deepstack.cards import card_tools
from deepstack.solver.tree_builder import Node
from deepstack.play.player import DeepStackPlayer
from deepstack.solver.continual_resolving import MidHandResumeError


ACPC_CARD_RANKS = '23456789TJQKA'
ACPC_CARD_SUITS = 'cdhs'


def acpc_card_to_ours(acpc: str) -> int:
    """Convert ACPC card string (e.g. 'Ah') to our 0-51 representation."""
    rank_char = acpc[0]
    suit_char = acpc[1]
    rank = ACPC_CARD_RANKS.index(rank_char)
    suit = ACPC_CARD_SUITS.index(suit_char)
    return rank * 4 + suit


def our_card_to_acpc(card: int) -> str:
    """Convert our 0-51 card to ACPC string."""
    rank = card // 4
    suit = card % 4
    return ACPC_CARD_RANKS[rank] + ACPC_CARD_SUITS[suit]


def parse_acpc_cards(cards_str: str) -> list:
    """Parse a string of card pairs (e.g. 'AhKd') into list of our card ints."""
    if not cards_str:
        return []
    result = []
    for i in range(0, len(cards_str), 2):
        result.append(acpc_card_to_ours(cards_str[i:i+2]))
    return result


def parse_matchstate(msg: str) -> dict:
    """Parse an ACPC MATCHSTATE message.

    Returns dict with: position, hand_number, actions_by_street, 
    my_hand, opponent_hand, board_cards, raw_message.
    """
    msg = msg.strip()
    match = re.match(
        r'^MATCHSTATE:(\d):(\d+):([^:]*):(.*)$', msg)
    if not match:
        raise ValueError(f'Invalid MATCHSTATE: {msg}')

    position = int(match.group(1))
    hand_number = int(match.group(2))
    actions_str = match.group(3)
    cards_str = match.group(4)

    actions_by_street = actions_str.split('/')

    cards_parts = cards_str.split('/')
    hands_str = cards_parts[0]
    hand_strs = hands_str.split('|')

    my_hand_str = hand_strs[position] if position < len(hand_strs) else ''
    opp_idx = 1 - position
    opp_hand_str = hand_strs[opp_idx] if opp_idx < len(hand_strs) else ''

    board_cards = []
    for bp in cards_parts[1:]:
        board_cards.extend(parse_acpc_cards(bp))

    return {
        'position': position,
        'hand_number': hand_number,
        'actions_by_street': actions_by_street,
        'my_hand': parse_acpc_cards(my_hand_str),
        'opponent_hand': parse_acpc_cards(opp_hand_str),
        'board_cards': board_cards,
        'raw_message': msg,
    }


def compute_game_state(parsed: dict) -> dict:
    """From parsed MATCHSTATE, compute the current game state.

    Returns dict with: street, board, bets, current_player, our_player,
    hand_finished, num_actions_this_round, last_full_raise_size,
    acted_since_last_full_raise.

    The last two are the no-limit raise-legality state, tracked exactly the
    way game_manager.GameState does: a raise reopens betting only if it is at
    least as large as the previous full raise, and a player who has already
    acted since the last full raise may not re-raise a short all-in. Without
    them the bot offers the dealer re-raises it will reject.
    """
    position = parsed['position']

    # ACPC position: 0 = dealer/SB (P1), 1 = BB (P2)
    our_player = Players.P1 if position == 0 else Players.P2

    num_board = len(parsed['board_cards'])
    if num_board == 0:
        street = settings.PREFLOP
    elif num_board == 3:
        street = settings.FLOP
    elif num_board == 4:
        street = settings.TURN
    else:
        street = settings.RIVER

    bet_p1 = settings.small_blind
    bet_p2 = settings.big_blind
    acting_player = Players.P1
    hand_finished = False
    num_actions_this_round = 0
    last_full_raise_size = float(settings.big_blind)
    acted_since_last_full_raise = [False, False]  # index 0 = P1, 1 = P2

    # Reconstruct the state street-by-street.  In heads-up hold'em the dealer
    # acts first preflop, and the non-dealer acts first on all later streets.
    actions_by_street = parsed['actions_by_street']
    for st_idx in range(street + 1):
        street_actions_str = actions_by_street[st_idx] if st_idx < len(actions_by_street) else ''
        acting_player = Players.P1 if st_idx == settings.PREFLOP else Players.P2
        num_actions_this_round = 0
        # Min-raise state resets each street, like tree_builder chance nodes
        # and game_manager.deal_next_street.
        last_full_raise_size = float(settings.big_blind)
        acted_since_last_full_raise = [False, False]

        i = 0
        while i < len(street_actions_str):
            ch = street_actions_str[i]
            if ch == 'f':
                hand_finished = True
                break
            elif ch == 'c':
                if acting_player == Players.P1:
                    bet_p1 = bet_p2
                else:
                    bet_p2 = bet_p1
                acted_since_last_full_raise[acting_player - 1] = True
                acting_player = 3 - acting_player
                num_actions_this_round += 1
                i += 1
            elif ch == 'r':
                j = i + 1
                while j < len(street_actions_str) and street_actions_str[j].isdigit():
                    j += 1
                amount = int(street_actions_str[i+1:j])
                # ACPC 'rN' is a raise TO N total chips, so the raise SIZE is
                # measured against what the opponent has already committed.
                opponent_bet = bet_p2 if acting_player == Players.P1 else bet_p1
                raise_size = amount - opponent_bet
                if acting_player == Players.P1:
                    bet_p1 = amount
                else:
                    bet_p2 = amount
                if raise_size >= max(last_full_raise_size, settings.big_blind):
                    # A full raise reopens betting for everyone.
                    last_full_raise_size = raise_size
                    acted_since_last_full_raise = [False, False]
                acted_since_last_full_raise[acting_player - 1] = True
                acting_player = 3 - acting_player
                num_actions_this_round += 1
                i = j
            else:
                i += 1

        if hand_finished:
            break

    return {
        'street': street,
        'board': parsed['board_cards'],
        'bets': [bet_p1, bet_p2],
        'current_player': acting_player,
        'our_player': our_player,
        'hand_finished': hand_finished,
        'num_actions_this_round': num_actions_this_round,
        'last_full_raise_size': last_full_raise_size,
        'acted_since_last_full_raise': acted_since_last_full_raise,
    }


def action_to_acpc(action: dict) -> str:
    """Convert our action dict to ACPC action string."""
    if action['action'] == 'fold':
        return 'f'
    elif action['action'] == 'call':
        return 'c'
    elif action['action'] == 'raise':
        return f'r{action["raise_amount"]}'
    else:
        raise ValueError(f'Unknown action: {action}')


class ACPCClient:
    """Connects to an ACPC dealer server and plays poker."""

    def __init__(self, server: str, port: int, player: DeepStackPlayer):
        self.server = server
        self.port = port
        self.player = player
        self.sock: socket.socket = None
        self.last_hand_number = -1
        self.skip_hand_number = None

    def connect(self):
        """Connect to the ACPC dealer server."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((self.server, self.port))
        self._send('VERSION:2.0.0')
        print(f'Connected to {self.server}:{self.port}')

    def _send(self, msg: str):
        self.sock.sendall((msg + '\r\n').encode())

    def _recv(self) -> str:
        data = b''
        while b'\r\n' not in data:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError('Server disconnected')
            data += chunk
        return data.decode().strip()

    def run(self):
        """Main loop: receive states, compute actions, send responses."""
        try:
            while True:
                msg = self._recv()
                if not msg:
                    continue

                print(f'Received: {msg}')

                if msg.startswith('#') or msg.startswith(';'):
                    continue

                parsed = parse_matchstate(msg)
                state = compute_game_state(parsed)

                if state['hand_finished']:
                    print('  Hand finished, waiting...')
                    continue

                if state['current_player'] != state['our_player']:
                    print('  Not our turn, waiting...')
                    continue

                if parsed['hand_number'] != self.last_hand_number:
                    self.last_hand_number = parsed['hand_number']
                    self.player.start_new_hand(
                        position=state['our_player'],
                        hand=parsed['my_hand'])
                    print(f'  New hand #{parsed["hand_number"]}, '
                          f'position=P{state["our_player"]}, '
                          f'hand={[card_tools.card_to_string(c) for c in parsed["my_hand"]]}')

                if (state['bets'][0] == state['bets'][1] == settings.stack):
                    print('  All-in, no action needed')
                    continue

                if parsed['hand_number'] == self.skip_hand_number:
                    print('  Skipping rest of resumed hand: check/call')
                    self._send(f'{msg}:c')
                    continue

                try:
                    action = self.player.act(
                        board=state['board'],
                        bets=state['bets'],
                        street=state['street'],
                        current_player=state['our_player'],
                        num_actions_this_round=state['num_actions_this_round'],
                        last_full_raise_size=state['last_full_raise_size'],
                        acted_since_last_full_raise=state[
                            'acted_since_last_full_raise'])
                except MidHandResumeError as exc:
                    # Joined mid-hand: per-hand solver state never existed.
                    # Check/call is always legal in ACPC; play it out rather
                    # than crashing the client off the table.
                    print(f'  Mid-hand resume ({exc}); '
                          f'check/call through this hand')
                    self.skip_hand_number = parsed['hand_number']
                    self._send(f'{msg}:c')
                    continue

                acpc_action = action_to_acpc(action)
                response = f'{msg}:{acpc_action}'
                print(f'  Action: {action} → {acpc_action}')
                self._send(response)

        except KeyboardInterrupt:
            print('\nDisconnecting...')
        finally:
            if self.sock:
                self.sock.close()


def main():
    parser = argparse.ArgumentParser(description='DeepStack ACPC Client')
    parser.add_argument('--server', default='localhost',
                        help='ACPC dealer server address')
    parser.add_argument('--port', type=int, required=True,
                        help='ACPC dealer server port')
    parser.add_argument('--no-models', action='store_true',
                        help='Run without trained models')
    parser.add_argument('--cfr-iters', type=str, default=None,
                        help='Override CFR iterations (default: Table S3, e.g. '
                             'turn=1000). "800" = all streets; '
                             '"turn=500,river=1500" = per street. Omitted '
                             'iterations keep their Table S3 ratio.')
    args = parser.parse_args()

    from deepstack import settings
    settings.apply_cfr_iter_overrides(args.cfr_iters)

    player = DeepStackPlayer(load_models=not args.no_models)
    client = ACPCClient(args.server, args.port, player)
    client.connect()
    client.run()


if __name__ == '__main__':
    main()

