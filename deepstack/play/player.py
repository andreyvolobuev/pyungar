"""DeepStack NLHE player.

Wraps ContinualResolving into a simple player interface.
Can be used standalone or connected to an external protocol.
"""

import os
import torch

from deepstack import settings
from deepstack.settings import Players
from deepstack.cards import card_tools
from deepstack.solver.tree_builder import Node
from deepstack.solver.continual_resolving import ContinualResolving


class DeepStackPlayer:
    """Main DeepStack NLHE player."""

    def __init__(self, load_models: bool = True):
        self.flop_nn = None
        self.turn_nn = None
        self.aux_nn = None

        if load_models:
            self._load_models()

        self.resolver = ContinualResolving(
            nn_value_flop=self.flop_nn,
            nn_value_turn=self.turn_nn,
            nn_value_aux=self.aux_nn,
        )

        self.position: int = Players.P1
        self.hand_cards: list = []
        self.hand_index: int = -1

    def _load_models(self):
        from deepstack.nets.value_nn import ValueNn

        flop_path = os.path.join(settings.model_directory, 'flop_value_net.pt')
        turn_path = os.path.join(settings.model_directory, 'turn_value_net.pt')
        aux_path = os.path.join(settings.model_directory, 'preflop_value_net.pt')

        if os.path.exists(turn_path):
            print('Loading turn value network...')
            self.turn_nn = ValueNn(settings.TURN)
        else:
            print('Warning: no turn model found, flop will use zero CFVs at boundary')

        if os.path.exists(flop_path):
            print('Loading flop value network...')
            self.flop_nn = ValueNn(settings.FLOP)
        else:
            print('Warning: no flop model found, preflop will use zero CFVs at boundary')

        if os.path.exists(aux_path):
            print('Loading auxiliary preflop value network...')
            self.aux_nn = ValueNn(settings.PREFLOP, bucket_count=settings.aux_bucket_count)
        else:
            print('Warning: no auxiliary preflop model found, preflop will fall back to flop/turn path')

    def start_new_hand(self, position: int, hand: list):
        self.position = position

        if isinstance(hand[0], str):
            self.hand_cards = [card_tools.string_to_card(c) for c in hand]
        else:
            self.hand_cards = list(hand)

        self.hand_index = card_tools.hand_index(self.hand_cards[0], self.hand_cards[1])
        self.resolver.start_new_hand(position, self.hand_index)

    @staticmethod
    def _build_node(board: list, bets: list, street: int,
                    current_player: int,
                    num_actions_this_round: int = 0,
                    last_full_raise_size: float = None,
                    acted_since_last_full_raise: list = None) -> Node:
        """Lookahead root for a public state.

        The last two arguments carry no-limit raise legality. Leaving them at
        the Node() defaults claims the pot is always reopened and the minimum
        raise is always one big blind, which is wrong after a short all-in.
        services/bot/engines.state_to_node builds the same node from a
        replayed state; the two must not diverge.
        """
        node = Node()
        node.board = card_tools.canonicalize_board(
            torch.tensor(board, dtype=torch.long))
        node.street = street
        node.current_player = current_player
        node.bets = torch.tensor(bets, dtype=settings.dtype,
                                 device=settings.device)
        node.terminal = False
        node.num_actions_this_round = int(num_actions_this_round)
        node.last_full_raise_size = float(
            settings.big_blind if last_full_raise_size is None
            else last_full_raise_size)
        node.acted_since_last_full_raise = (
            [False, False] if acted_since_last_full_raise is None
            else [bool(x) for x in acted_since_last_full_raise])
        return node

    def act(self, board: list, bets: list, street: int,
            current_player: int,
            num_actions_this_round: int = 0,
            last_full_raise_size: float = None,
            acted_since_last_full_raise: list = None) -> dict:
        assert current_player == self.position, \
            f"Not our turn: current_player={current_player}, position={self.position}"

        node = self._build_node(board, bets, street, current_player,
                                num_actions_this_round,
                                last_full_raise_size,
                                acted_since_last_full_raise)
        return self.resolver.compute_action(node)


if __name__ == '__main__':
    raise SystemExit('Use acpc_client.py or another front-end to run the player.')

