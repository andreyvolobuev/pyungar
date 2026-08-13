"""Game manager for local poker games: bot vs bot, human vs bot.

Manages the full game loop: dealing, betting, showdown, chip tracking.
Does NOT require a network connection — runs locally in one process.

Usage:
    python game_manager.py --mode human     # you vs bot
    python game_manager.py --mode selfplay  # bot vs bot
    python game_manager.py --mode selfplay --hands 100
"""

import random
import argparse
import torch
from typing import Optional

from deepstack import settings
from deepstack.settings import Players, Actions
from deepstack.cards import card_tools
from deepstack.cards import evaluator


class GameState:
    """Tracks the state of a single poker hand."""

    def __init__(self, hand_number: int = 0):
        self.hand_number = hand_number
        self.deck = list(range(settings.card_count))
        random.shuffle(self.deck)

        self.hands = {
            Players.P1: [self.deck.pop(), self.deck.pop()],
            Players.P2: [self.deck.pop(), self.deck.pop()],
        }
        self.board: list = []
        self.street = settings.PREFLOP
        self.bets = {Players.P1: 0, Players.P2: 0}
        self.pot = 0

        self.bets[Players.P1] = settings.small_blind
        self.bets[Players.P2] = settings.big_blind

        # In heads-up NLHE the dealer / small blind acts first preflop.
        self.current_player = Players.P1
        self.actions_this_street = 0
        self.last_full_raise_size = settings.big_blind
        self.acted_since_last_full_raise = {Players.P1: False, Players.P2: False}
        self.finished = False
        self.folded_player: Optional[int] = None
        self.history: list = []

    @property
    def board_tensor(self) -> torch.Tensor:
        return torch.tensor(self.board, dtype=torch.long)

    def hand_str(self, player: int) -> str:
        h = self.hands[player]
        return card_tools.card_to_string(h[0]) + card_tools.card_to_string(h[1])

    def board_str(self) -> str:
        return ' '.join(card_tools.card_to_string(c) for c in self.board) if self.board else '(none)'

    def deal_next_street(self):
        """Deal community cards for the next street."""
        if self.street == settings.PREFLOP:
            for _ in range(3):
                self.board.append(self.deck.pop())
            self.street = settings.FLOP
        elif self.street == settings.FLOP:
            self.board.append(self.deck.pop())
            self.street = settings.TURN
        elif self.street == settings.TURN:
            self.board.append(self.deck.pop())
            self.street = settings.RIVER

        # Postflop (flop/turn/river): BB acts first in HU NLHE — matches tree_builder
        # and acpc_client (non-dealer first after preflop).
        self.current_player = Players.P2
        self.actions_this_street = 0
        # Min-raise state resets each street, like tree_builder chance nodes.
        self.last_full_raise_size = settings.big_blind
        self.acted_since_last_full_raise = {Players.P1: False, Players.P2: False}

    def apply_action(self, action: dict):
        """Apply an action to the game state.

        Args:
            action: {'action': 'fold'|'call'|'raise', 'raise_amount': int}
        """
        self.history.append({
            'player': self.current_player,
            'street': self.street,
            'action': action,
        })

        if action['action'] == 'fold':
            self.folded_player = self.current_player
            self.finished = True
            return

        opponent = 3 - self.current_player

        if action['action'] == 'call':
            self.bets[self.current_player] = self.bets[opponent]
            self.acted_since_last_full_raise[self.current_player] = True
        elif action['action'] == 'raise':
            old_opp_bet = self.bets[opponent]
            raise_size = action['raise_amount'] - old_opp_bet
            self.bets[self.current_player] = action['raise_amount']
            if raise_size >= max(self.last_full_raise_size, settings.big_blind):
                self.last_full_raise_size = raise_size
                self.acted_since_last_full_raise = {Players.P1: False, Players.P2: False}
            self.acted_since_last_full_raise[self.current_player] = True

        self.actions_this_street += 1

        if self._street_is_over():
            if self.street == settings.RIVER:
                self.finished = True
            else:
                self.pot = self.bets[Players.P1] + self.bets[Players.P2]
                self.deal_next_street()
        else:
            self.current_player = opponent

    def _street_is_over(self) -> bool:
        # BB keeps the option after an SB limp (matches tree_builder): a round
        # closes only once both players acted and the bets are equal.
        if self.actions_this_street < 2:
            return False
        return self.bets[Players.P1] == self.bets[Players.P2]

    def get_winner_and_chips(self) -> tuple:
        """Determine the winner and chip exchange.

        Returns:
            (winner_player, chips_won) or (None, 0) for split pot.
        """
        pot = self.bets[Players.P1] + self.bets[Players.P2]

        if self.folded_player is not None:
            winner = 3 - self.folded_player
            return winner, pot - self.bets[winner]

        board_t = self.board_tensor
        from treys import Card as TreysCard, Evaluator as TreysEvaluator
        treys_eval = TreysEvaluator()

        def eval_hand(player):
            h = self.hands[player]
            treys_hand = [evaluator.our_card_to_treys(c) for c in h]
            treys_board = [evaluator.our_card_to_treys(c) for c in self.board]
            return treys_eval.evaluate(treys_board, treys_hand)

        rank_p1 = eval_hand(Players.P1)
        rank_p2 = eval_hand(Players.P2)

        if rank_p1 < rank_p2:
            return Players.P1, pot - self.bets[Players.P1]
        elif rank_p2 < rank_p1:
            return Players.P2, pot - self.bets[Players.P2]
        else:
            return None, 0


STREET_NAMES = {
    settings.PREFLOP: 'Preflop',
    settings.FLOP: 'Flop',
    settings.TURN: 'Turn',
    settings.RIVER: 'River',
}


class HumanPlayer:
    """Human player that reads input from terminal."""

    def __init__(self, name: str = 'Human'):
        self.name = name
        self.position: int = 0
        self.hand_cards: list = []

    def start_new_hand(self, position: int, hand: list):
        self.position = position
        self.hand_cards = list(hand)

    def act(self, board, bets, street, current_player,
            num_actions_this_round: int = 0,
            last_full_raise_size: float = None,
            acted_since_last_full_raise: list = None) -> dict:
        hand_str = (card_tools.card_to_string(self.hand_cards[0]) + ' ' +
                    card_tools.card_to_string(self.hand_cards[1]))
        print(f'\n  Your hand: {hand_str}')
        my_bet = bets[0] if current_player == 1 else bets[1]
        opp_bet = bets[1] if current_player == 1 else bets[0]
        to_call = opp_bet - my_bet

        # Same no-limit raise rules the bot plays under (tree_builder /
        # hand_replay): the minimum raise increment is the last FULL raise
        # size, and a short all-in does not reopen the betting for a player
        # who already acted since the last full raise.
        lfrs = (settings.big_blind if last_full_raise_size is None
                else last_full_raise_size)
        acted = ([False, False] if acted_since_last_full_raise is None
                 else list(acted_since_last_full_raise))
        my_idx = 0 if current_player == 1 else 1
        raise_reopened = not (to_call > 0 and acted[my_idx])
        min_raise_to = opp_bet + max(lfrs, settings.big_blind)

        print(f'  To call: {to_call:.0f} chips')
        if raise_reopened:
            print(f'  Options: (f)old, (c)all/check, (r)aise <amount> '
                  f'(min raise to {min(min_raise_to, settings.stack):.0f})')
        else:
            print(f'  Options: (f)old, (c)all/check '
                  f'(betting not reopened — no raise)')

        while True:
            raw = input('  Your action: ').strip().lower()
            if raw == 'f':
                return {'action': 'fold'}
            elif raw == 'c':
                return {'action': 'call'}
            elif raw.startswith('r'):
                if not raise_reopened:
                    print('  You already acted and the last raise was short '
                          '— call or fold only.')
                    continue
                try:
                    amount = int(raw[1:].strip())
                    if amount > settings.stack:
                        amount = settings.stack
                    # All-in for less than a min-raise is always allowed.
                    if amount < min_raise_to and amount < settings.stack:
                        print(f'  Raise must be to at least {min_raise_to:.0f} '
                              f'(or all-in {settings.stack})')
                        continue
                    if amount <= opp_bet:
                        print(f'  Raise must exceed the opponent bet '
                              f'{opp_bet:.0f}')
                        continue
                    return {'action': 'raise', 'raise_amount': amount}
                except ValueError:
                    print('  Usage: r <amount> (e.g. r500)')
            else:
                print('  Invalid input. Use f, c, or r<amount>')


def run_hand(player1, player2, hand_number: int = 0,
             verbose: bool = True) -> tuple:
    """Play a single hand between two players.

    Args:
        player1: player object with start_new_hand() and act() methods.
        player2: same.
        hand_number: hand counter.
        verbose: print hand progress.
    Returns:
        (p1_profit, p2_profit) in chips.
    """
    game = GameState(hand_number)
    players = {Players.P1: player1, Players.P2: player2}

    for p in [Players.P1, Players.P2]:
        players[p].start_new_hand(
            position=p, hand=game.hands[p])

    if verbose:
        print(f'\n{"="*60}')
        print(f'Hand #{hand_number}')
        print(f'  P1 (SB): {game.hand_str(Players.P1)}')
        print(f'  P2 (BB): {game.hand_str(Players.P2)}')
        print(f'  Blinds: SB={settings.small_blind}, BB={settings.big_blind}')

    last_printed_street = -1
    while not game.finished:
        if verbose:
            if game.street != last_printed_street:
                print(f'\n  --- {STREET_NAMES[game.street]} ---')
                if game.board:
                    print(f'  Board: {game.board_str()}')
                last_printed_street = game.street
            p_name = f'P{game.current_player}'
            print(f'  {p_name} to act | '
                  f'Bets: P1={game.bets[Players.P1]:.0f}, '
                  f'P2={game.bets[Players.P2]:.0f}')

        cp = game.current_player

        # Both stacks are in: nothing left to decide, run the board out
        # without prompting anyone (a solve here is wasted work, and a human
        # was previously asked to "act" street after street).
        if (game.bets[Players.P1] >= settings.stack
                and game.bets[Players.P2] >= settings.stack):
            game.apply_action({'action': 'call'})
            continue

        bets_list = [game.bets[Players.P1], game.bets[Players.P2]]

        action = players[cp].act(
            board=game.board,
            bets=bets_list,
            street=game.street,
            current_player=cp,
            num_actions_this_round=game.actions_this_street,
            last_full_raise_size=game.last_full_raise_size,
            acted_since_last_full_raise=[
                game.acted_since_last_full_raise[Players.P1],
                game.acted_since_last_full_raise[Players.P2],
            ],
        )

        if verbose:
            a = action['action']
            if a == 'raise':
                print(f'  P{cp} raises to {action["raise_amount"]:.0f}')
            else:
                print(f'  P{cp} {a}s')

        game.apply_action(action)

    winner, chips_won = game.get_winner_and_chips()

    if verbose:
        print(f'\n  --- Showdown ---')
        if game.board:
            print(f'  Board: {game.board_str()}')
        print(f'  P1: {game.hand_str(Players.P1)}')
        print(f'  P2: {game.hand_str(Players.P2)}')
        if winner is None:
            print(f'  Result: SPLIT POT')
        elif game.folded_player:
            print(f'  Result: P{winner} wins {chips_won:.0f} (P{game.folded_player} folded)')
        else:
            print(f'  Result: P{winner} wins {chips_won:.0f} at showdown')

    if winner == Players.P1:
        return chips_won, -chips_won
    elif winner == Players.P2:
        return -chips_won, chips_won
    else:
        return 0, 0


def run_match(player1, player2, num_hands: int = 100,
              verbose: bool = True, alternate: bool = True):
    """Play multiple hands, alternating positions.

    Args:
        player1: first player.
        player2: second player.
        num_hands: number of hands to play.
        verbose: print each hand.
        alternate: swap positions every hand.
    """
    total_p1 = 0
    total_p2 = 0

    for h in range(num_hands):
        if alternate and h % 2 == 1:
            # player1 sits in seat P2 this hand, so their profit is the
            # SECOND value. Hands are zero-sum, so subtracting (the old code)
            # was exactly crediting each player with the opponent's result.
            p1_profit, p2_profit = run_hand(player2, player1, h, verbose)
            total_p1 += p2_profit
            total_p2 += p1_profit
        else:
            p1_profit, p2_profit = run_hand(player1, player2, h, verbose)
            total_p1 += p1_profit
            total_p2 += p2_profit

        if verbose or (h + 1) % 10 == 0:
            avg_bb = total_p1 / ((h + 1) * settings.big_blind) * 1000
            print(f'\n  [After {h+1} hands] '
                  f'P1: {total_p1:+.0f} | P2: {total_p2:+.0f} | '
                  f'P1 rate: {avg_bb:+.1f} mBB/hand')

    print(f'\n{"="*60}')
    print(f'Match complete: {num_hands} hands')
    print(f'  Player 1: {total_p1:+.0f} chips')
    print(f'  Player 2: {total_p2:+.0f} chips')
    avg_bb = total_p1 / (num_hands * settings.big_blind) * 1000
    print(f'  P1 win rate: {avg_bb:+.1f} mBB/hand')
    return total_p1, total_p2


def main():
    parser = argparse.ArgumentParser(description='DeepStack NLHE Game Manager')
    parser.add_argument('--mode', choices=['human', 'selfplay'],
                        default='human',
                        help='Game mode: human vs bot, or bot vs bot')
    parser.add_argument('--hands', type=int, default=10,
                        help='Number of hands for selfplay (default: 10)')
    parser.add_argument('--no-models', action='store_true',
                        help='Run bots without trained models')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='Print detailed hand info')
    parser.add_argument('--cfr-iters', type=str, default=None,
                        help='Override CFR iterations (default: Table S3, e.g. '
                             'turn=1000). "800" = all streets; '
                             '"turn=500,river=1500" = per street. Omitted '
                             'iterations keep their Table S3 ratio.')
    args = parser.parse_args()

    settings.apply_cfr_iter_overrides(args.cfr_iters)

    from deepstack.play.player import DeepStackPlayer

    if args.mode == 'human':
        print('=== Human vs DeepStack ===')
        print(f'Stack: {settings.stack}, Blinds: {settings.small_blind}/{settings.big_blind}')
        print()

        bot = DeepStackPlayer(load_models=not args.no_models)
        human = HumanPlayer('You')

        run_match(human, bot, num_hands=args.hands, verbose=True)

    elif args.mode == 'selfplay':
        print('=== DeepStack Self-Play ===')
        print(f'Stack: {settings.stack}, Blinds: {settings.small_blind}/{settings.big_blind}')
        print(f'Hands: {args.hands}')
        print()

        bot1 = DeepStackPlayer(load_models=not args.no_models)
        bot2 = DeepStackPlayer(load_models=not args.no_models)

        run_match(bot1, bot2, num_hands=args.hands, verbose=args.verbose)


if __name__ == '__main__':
    main()

