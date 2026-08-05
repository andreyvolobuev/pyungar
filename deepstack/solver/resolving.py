import torch
from typing import Optional

from deepstack import settings
from deepstack.solver.tree_builder import PokerTreeBuilder, Node
from deepstack.solver.lookahead import Lookahead


class Resolving:
    """Depth-limited re-solving at a node of the public tree."""

    def __init__(self, force_hand_level: bool = False,
                 linear_averaging: bool = False,
                 use_native: bool = False):
        self.tree_builder = PokerTreeBuilder()
        self.lookahead: Optional[Lookahead] = None
        self.lookahead_tree: Optional[Node] = None
        self.resolve_results: Optional[dict] = None
        self._force_hand_level = force_hand_level
        self._linear_averaging = linear_averaging
        self._use_native = use_native

    def _create_lookahead_tree(self, node: Node, nn_value=None,
                               final_nn_value=None,
                               bet_sizing=None):
        limit = (nn_value is not None) or (final_nn_value is not None)
        self.lookahead_tree = self.tree_builder.build_tree(
            node, limit_to_street=limit, bet_sizing=bet_sizing)

    def resolve_first_node(self, node: Node,
                           player_range: torch.Tensor,
                           opponent_range: torch.Tensor,
                           nn_value=None,
                           final_nn_value=None,
                           bet_sizing=None) -> dict:
        self._create_lookahead_tree(node, nn_value=nn_value,
                                    final_nn_value=final_nn_value,
                                    bet_sizing=bet_sizing)

        self.lookahead = Lookahead(force_hand_level=self._force_hand_level,
                                   linear_averaging=self._linear_averaging,
                                   use_native=self._use_native)
        self.lookahead.build_lookahead(self.lookahead_tree,
                                       nn_value=nn_value,
                                       final_nn_value=final_nn_value)
        self.lookahead.resolve_first_node(player_range, opponent_range)

        self.resolve_results = self.lookahead.get_results()
        return self.resolve_results

    def resolve(self, node: Node,
                player_range: torch.Tensor,
                opponent_cfvs: torch.Tensor,
                nn_value=None,
                final_nn_value=None,
                bet_sizing=None,
                warm_start_mode: str = 'none',
                warm_start_range=None) -> dict:
        self._create_lookahead_tree(node, nn_value=nn_value,
                                    final_nn_value=final_nn_value,
                                    bet_sizing=bet_sizing)

        self.lookahead = Lookahead(force_hand_level=self._force_hand_level,
                                   linear_averaging=self._linear_averaging,
                                   use_native=self._use_native)
        self.lookahead.build_lookahead(self.lookahead_tree,
                                       nn_value=nn_value,
                                       final_nn_value=final_nn_value)
        self.lookahead.resolve(player_range, opponent_cfvs,
                               warm_start_mode=warm_start_mode,
                               warm_start_range=warm_start_range)

        self.resolve_results = self.lookahead.get_results()
        return self.resolve_results

    def get_possible_actions(self) -> list:
        return self.lookahead_tree.actions

    def get_root_cfv(self) -> torch.Tensor:
        return self.resolve_results['root_cfvs']

    def get_root_cfv_both_players(self) -> torch.Tensor:
        return self.resolve_results['root_cfvs_both_players']

    def get_action_cfv(self, action: int) -> torch.Tensor:
        action_id = self._action_to_action_id(action)
        return self.resolve_results['children_cfvs'][action_id]

    def get_chance_action_cfv(self, action: int, board: torch.Tensor) -> torch.Tensor:
        action_id = self._action_to_action_id(action)
        return self.lookahead.get_chance_action_cfv(action_id, board)

    def get_action_strategy(self, action: int) -> torch.Tensor:
        action_id = self._action_to_action_id(action)
        return self.resolve_results['strategy'][action_id]

    def get_opponent_range(self) -> torch.Tensor:
        return self.resolve_results['opponent_range']

    def _action_to_action_id(self, action: int) -> int:
        actions = self.get_possible_actions()
        for i, a in enumerate(actions):
            if a == action:
                return i
        raise ValueError(f'Action {action} not found in {actions}')
