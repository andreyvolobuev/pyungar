import torch
from typing import Optional

from deepstack import settings
from deepstack.settings import NodeType, Actions, Players
from deepstack.cards import card_tools
from deepstack.solver.bet_sizing import BetSizing


class Node:
    """A node in the public game tree."""

    def __init__(self):
        self.node_type: int = NodeType.inner_node
        self.street: int = 0
        self.board: Optional[torch.Tensor] = None
        self.current_player: int = Players.P1
        self.bets: list[float] = [0.0, 0.0]
        self.pot: float = 0.0
        self.children: list['Node'] = []
        self.parent: Optional['Node'] = None
        self.terminal: bool = False
        self.actions: list[int] = []
        self.depth: int = 0
        self.num_actions_this_round: int = 0
        self.lookahead_layer: int = 0
        self.last_full_raise_size: float = float(settings.big_blind)
        self.acted_since_last_full_raise: list[bool] = [False, False]


class PokerTreeBuilder:
    """Builds a sparse lookahead tree for HUNL."""

    def __init__(self):
        self.limit_to_street: bool = False
        self._override_bet_sizing = None

    def build_tree(self, root_node: Node,
                   limit_to_street: bool = False,
                   bet_sizing=None) -> Node:
        root = Node()
        root.street = root_node.street
        root.bets = list(root_node.bets)
        root.current_player = root_node.current_player
        root.board = root_node.board.clone() if root_node.board is not None else None
        root.num_actions_this_round = int(getattr(root_node, 'num_actions_this_round', 0))
        root.lookahead_layer = 0
        root.last_full_raise_size = float(
            getattr(root_node, 'last_full_raise_size', settings.big_blind)
        )
        acted = getattr(root_node, 'acted_since_last_full_raise', [False, False])
        root.acted_since_last_full_raise = [bool(acted[0]), bool(acted[1])]

        self.limit_to_street = limit_to_street
        self._override_bet_sizing = bet_sizing

        self._build_tree_dfs(root)
        return root

    def _fill_additional_attributes(self, node: Node):
        node.pot = min(node.bets)

    def _build_tree_dfs(self, node: Node):
        self._fill_additional_attributes(node)
        children = self._get_children_nodes(node)
        node.children = children
        node.actions = []

        depth = 0
        for child in children:
            child.parent = node
            self._build_tree_dfs(child)
            depth = max(depth, child.depth)

            if child.node_type == NodeType.terminal_fold:
                node.actions.append(Actions.fold)
            elif child.node_type in (NodeType.terminal_call, NodeType.chance_node):
                node.actions.append(Actions.ccall)
            elif max(child.bets) > max(node.bets):
                node.actions.append(int(max(child.bets)))
            else:
                node.actions.append(Actions.ccall)

        node.depth = depth + 1

    def _get_children_nodes(self, node: Node) -> list[Node]:
        if node.terminal:
            return []
        if node.current_player == Players.chance:
            return self._get_children_chance_node(node)
        return self._get_children_player_node(node)

    def _get_children_chance_node(self, node: Node) -> list[Node]:
        assert node.current_player == Players.chance

        if self.limit_to_street:
            return []

        next_boards = card_tools.get_next_round_boards(node.board)
        children = []
        first_player = Players.P2  # BB acts first on flop/turn/river in HU

        for i in range(next_boards.shape[0]):
            child = Node()
            child.node_type = NodeType.inner_node
            child.street = node.street + 1
            child.board = next_boards[i]
            child.current_player = first_player
            child.bets = list(node.bets)
            child.num_actions_this_round = 0
            # Table S3: the First/Second action columns describe only the first
            # two decision layers of the re-solve root; everything deeper —
            # including the river continuation inside a turn lookahead — uses
            # "Remaining Actions" (F, C, P, A). Clamp to >= 2 so post-chance
            # layers always take the sparse default sizing (a chance node can
            # sit at layer 1 when the root player's call closes the round).
            child.lookahead_layer = max(node.lookahead_layer, 2)
            child.last_full_raise_size = float(settings.big_blind)
            child.acted_since_last_full_raise = [False, False]
            children.append(child)

        return children

    def _get_bet_sizing_for_node(self, node: Node) -> BetSizing:
        if self._override_bet_sizing is not None:
            return self._override_bet_sizing

        street = node.street
        layer = getattr(node, 'lookahead_layer', 0)
        if layer == 0:
            fracs = settings.bet_sizing_first_action.get(
                street, settings.bet_sizing_default)
        elif layer == 1:
            fracs = settings.bet_sizing_second_action.get(
                street, settings.bet_sizing_default)
        else:
            fracs = settings.bet_sizing_default
        return BetSizing(fracs)

    def _get_children_player_node(self, node: Node) -> list[Node]:
        assert node.current_player in (Players.P1, Players.P2)

        children = []
        cp = node.current_player
        opp = 3 - cp
        cp_idx = cp - 1
        opp_idx = opp - 1

        cp_bet = float(node.bets[cp_idx])
        opp_bet = float(node.bets[opp_idx])
        facing_bet = cp_bet + 1e-9 < opp_bet

        if facing_bet:
            fold = Node()
            fold.node_type = NodeType.terminal_fold
            fold.terminal = True
            fold.street = node.street
            fold.board = node.board
            fold.current_player = opp
            fold.bets = list(node.bets)
            fold.lookahead_layer = node.lookahead_layer + 1
            fold.last_full_raise_size = node.last_full_raise_size
            fold.acted_since_last_full_raise = list(node.acted_since_last_full_raise)
            children.append(fold)

        new_bets = [max(node.bets)] * 2
        is_allin = max(new_bets) >= settings.stack
        round_ends = node.num_actions_this_round >= 1

        if round_ends:
            is_last_street = node.street == settings.RIVER
            if is_last_street or is_allin:
                call_node = Node()
                call_node.node_type = NodeType.terminal_call
                call_node.terminal = True
                call_node.street = node.street
                call_node.board = node.board
                call_node.current_player = opp
                call_node.bets = new_bets
                call_node.lookahead_layer = node.lookahead_layer + 1
                call_node.last_full_raise_size = node.last_full_raise_size
                call_node.acted_since_last_full_raise = list(node.acted_since_last_full_raise)
                children.append(call_node)
            else:
                chance = Node()
                chance.node_type = NodeType.chance_node
                chance.street = node.street
                chance.board = node.board
                chance.current_player = Players.chance
                chance.bets = new_bets
                chance.lookahead_layer = node.lookahead_layer + 1
                chance.last_full_raise_size = float(settings.big_blind)
                chance.acted_since_last_full_raise = [False, False]
                children.append(chance)
        else:
            check_node = Node()
            check_node.node_type = NodeType.inner_node
            check_node.terminal = False
            check_node.street = node.street
            check_node.board = node.board
            check_node.current_player = opp
            check_node.bets = new_bets
            check_node.num_actions_this_round = node.num_actions_this_round + 1
            check_node.lookahead_layer = node.lookahead_layer + 1
            check_node.last_full_raise_size = node.last_full_raise_size
            acted = list(node.acted_since_last_full_raise)
            acted[cp_idx] = True
            check_node.acted_since_last_full_raise = acted
            children.append(check_node)

        bet_sizing = self._get_bet_sizing_for_node(node)
        possible_bets = bet_sizing.get_possible_bets(node)
        if possible_bets.numel() > 0:
            for i in range(possible_bets.shape[0]):
                child = Node()
                child.node_type = NodeType.inner_node
                child.terminal = False
                child.street = node.street
                child.board = node.board
                child.current_player = opp
                child.bets = possible_bets[i].tolist()
                child.num_actions_this_round = node.num_actions_this_round + 1
                child.lookahead_layer = node.lookahead_layer + 1

                raise_size = float(child.bets[cp_idx] - opp_bet)
                acted = list(node.acted_since_last_full_raise)
                if raise_size + 1e-9 >= max(float(node.last_full_raise_size), float(settings.big_blind)):
                    acted = [False, False]
                    child.last_full_raise_size = raise_size
                else:
                    child.last_full_raise_size = node.last_full_raise_size
                acted[cp_idx] = True
                child.acted_since_last_full_raise = acted
                children.append(child)

        return children
