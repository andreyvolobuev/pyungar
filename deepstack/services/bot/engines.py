"""Decision engines: a common interface over 'who decides the action'.

Engines consume a ReplayedState (exact game state incl. min-raise fields) and
return protocol-style actions {'action': 'fold'|'call'|'raise', 'amount'?}.
RandomEngine picks uniformly among legal actions (service works before any
model is trained); DeepStackEngine drives ContinualResolving with shared NNs.
"""

import random

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.solver.tree_builder import Node
from deepstack.solver.bet_sizing import BetSizing
from deepstack.services.bot.hand_replay import ReplayedState


def state_to_node(state: ReplayedState) -> Node:
    """Build a lookahead root Node from a replayed state.

    Unlike DeepStackPlayer.act, this carries last_full_raise_size and
    acted_since_last_full_raise so bet legality after unusual raise sequences
    is modeled exactly.
    """
    node = Node()
    node.board = card_tools.canonicalize_board(
        torch.tensor(state.board, dtype=torch.long))
    node.street = state.street
    node.current_player = state.current_player
    node.bets = torch.tensor(state.bets, dtype=settings.dtype,
                             device=settings.device)
    node.terminal = False
    node.num_actions_this_round = int(state.num_actions_this_round)
    node.last_full_raise_size = float(state.last_full_raise_size)
    node.acted_since_last_full_raise = list(state.acted_since_last_full_raise)
    return node


class RandomEngine:
    """Uniformly random but always-legal actions. No models needed."""

    name = 'random'

    def __init__(self, seed=None):
        self._rng = random.Random(seed)
        self.position = None

    def start_new_hand(self, position: int, hole_cards: list):
        self.position = position

    def act(self, state: ReplayedState) -> dict:
        assert state.current_player == self.position, (
            f'Not our turn: current={state.current_player}, we={self.position}')

        cp_idx = state.current_player - 1
        facing_bet = state.bets[cp_idx] < state.bets[1 - cp_idx]

        options = [{'action': 'call'}]
        if facing_bet:
            options.append({'action': 'fold'})
        possible = BetSizing().get_possible_bets(state_to_node(state))
        for row in possible:
            options.append({'action': 'raise',
                            'amount': int(round(float(row[cp_idx])))})
        return self._rng.choice(options)


class DeepStackEngine:
    """Continual re-solving player over shared value networks."""

    name = 'deepstack'

    def __init__(self, provider):
        self.provider = provider
        self.resolver = provider.new_resolver()
        self.position = None
        self.hand_index = -1

    def start_new_hand(self, position: int, hole_cards: list):
        self.position = position
        self.hand_index = card_tools.hand_index(hole_cards[0], hole_cards[1])
        self.resolver.start_new_hand(position, self.hand_index)

    def act(self, state: ReplayedState) -> dict:
        assert state.current_player == self.position, (
            f'Not our turn: current={state.current_player}, we={self.position}')

        result = self.resolver.compute_action(state_to_node(state))
        if result['action'] == 'raise':
            return {'action': 'raise', 'amount': int(result['raise_amount'])}
        return {'action': result['action']}
