"""Continual re-solving: maintains game state invariants across decisions."""

import threading

import torch
from typing import Optional
from collections import OrderedDict

from deepstack import settings
from deepstack.settings import Players, Actions
from deepstack.cards import card_tools
from deepstack.solver.tree_builder import Node
from deepstack.solver.resolving import Resolving
from deepstack.nets.next_round_value import NextRoundValue
from deepstack.nets.auxiliary_value import AuxiliaryValue

HC = card_tools.HAND_COUNT


class MidHandResumeError(Exception):
    """Raised when the first decision of a hand is not the hand's start node.

    Continual re-solving carries per-hand range/CFV state that lives only in
    memory. If that state is lost mid-hand (process restart, TTL eviction,
    manual delete) a later request cannot be answered correctly — the solver
    would otherwise return a preflop-root strategy for a non-root node. Fail
    loud so the client skips the hand instead of trusting a garbage action.
    """


def is_hand_start_node(position: int, node: Node) -> bool:
    """Whether ``node`` is the acting player's first decision of a fresh hand.

    In heads-up NLHE every hand opens preflop: P1 (SB) acts first with no
    prior action, and P2 (BB) faces its first decision after exactly one P1
    action. Anything else at decision 0 means the session was resumed
    mid-hand and the in-memory invariants are gone.
    """
    if node.street != settings.PREFLOP:
        return False
    num_actions = int(getattr(node, 'num_actions_this_round', 0))
    if position == Players.P1:
        return num_actions == 0
    return num_actions == 1


class _ResolvingCache:
    def __init__(self, max_size: int):
        self.max_size = max(1, int(max_size))
        self._cache: OrderedDict[tuple, Resolving] = OrderedDict()
        # Shared across tables in the bot service; entries are deterministic
        # per key, so a coarse lock is sufficient.
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            value = self._cache.get(key)
            if value is not None:
                self._cache.move_to_end(key)
            return value

    def put(self, key, value):
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_size:
                self._cache.popitem(last=False)


class ContinualResolving:
    def __init__(self, nn_value_flop=None, nn_value_turn=None, nn_value_aux=None,
                 shared_first_node=None, preflop_cache=None):
        """shared_first_node: optional (first_node_resolving, starting_cfvs_p1)
        from another instance with the same networks — skips the expensive
        first-node solve. preflop_cache: optional shared _ResolvingCache.
        """
        self.nn_value_flop = nn_value_flop
        self.nn_value_turn = nn_value_turn
        self.nn_value_aux = nn_value_aux

        self.position: int = Players.P1
        self.hand_index: int = -1
        self.decision_id: int = 0

        self.current_player_range: Optional[torch.Tensor] = None
        self.current_opponent_cfvs_bound: Optional[torch.Tensor] = None
        self.resolving: Optional[Resolving] = None
        self.last_node: Optional[Node] = None
        self.last_action: Optional[int] = None

        self._preflop_cache = (preflop_cache if preflop_cache is not None
                               else _ResolvingCache(settings.preflop_cache_max_size))

        self.starting_player_range = card_tools.get_uniform_range(
            torch.tensor([], dtype=torch.long))
        if shared_first_node is not None:
            self.first_node_resolving, self.starting_cfvs_p1 = shared_first_node
        else:
            self._solve_first_node()

    def _solve_first_node(self):
        first_node = Node()
        first_node.board = torch.tensor([], dtype=torch.long)
        first_node.street = settings.PREFLOP
        first_node.current_player = Players.P1
        first_node.bets = torch.tensor(
            [settings.small_blind, settings.big_blind],
            dtype=settings.dtype, device=settings.device)
        first_node.last_full_raise_size = float(settings.big_blind)
        first_node.acted_since_last_full_raise = [False, False]

        player_range = card_tools.get_uniform_range(first_node.board)
        opponent_range = card_tools.get_uniform_range(first_node.board)

        nn_value, final_nn_value = self._get_nn_values(first_node.street, first_node.board)

        self.first_node_resolving = Resolving()
        self.first_node_resolving.resolve_first_node(
            first_node,
            player_range,
            opponent_range,
            nn_value=nn_value,
            final_nn_value=final_nn_value,
        )

        self.starting_cfvs_p1 = self.first_node_resolving.get_root_cfv()
        self._preflop_cache.put(self._preflop_cache_key(first_node), self.first_node_resolving)

    def _get_nn_values(self, street: int, board: torch.Tensor):
        board = card_tools.canonicalize_board(board)

        if street == settings.PREFLOP:
            omitted_nn = None
            final_nn = None
            if self.nn_value_aux is not None:
                omitted_nn = AuxiliaryValue(self.nn_value_aux)
            if self.nn_value_flop is not None:
                final_nn = NextRoundValue(self.nn_value_flop, board)
                if omitted_nn is None:
                    omitted_nn = final_nn
            return omitted_nn, final_nn

        if street == settings.FLOP and self.nn_value_turn is not None:
            nn = NextRoundValue(self.nn_value_turn, board)
            return nn, None

        return None, None

    def _preflop_cache_key(self, node: Node) -> tuple:
        board_key = card_tools.board_to_key(node.board)
        if isinstance(node.bets, torch.Tensor):
            bets = tuple(float(x) for x in node.bets.detach().cpu().tolist())
        else:
            bets = tuple(float(x) for x in node.bets)
        bets = tuple(int(round(x)) for x in bets)
        return (
            'preflop',
            int(self.position),
            int(node.current_player),
            board_key,
            bets,
            int(getattr(node, 'num_actions_this_round', 0)),
            float(getattr(node, 'last_full_raise_size', settings.big_blind)),
            tuple(bool(x) for x in getattr(node, 'acted_since_last_full_raise', [False, False])),
        )

    def start_new_hand(self, position: int, hand_index: int):
        self.position = position
        self.hand_index = hand_index
        self.decision_id = 0
        self.last_node = None
        self.last_action = None
        self.current_player_range = None
        self.current_opponent_cfvs_bound = None
        self.current_opponent_range_estimate = None

    def compute_action(self, node: Node) -> dict:
        node.board = card_tools.canonicalize_board(node.board)
        self._resolve_node(node)
        sampled_action = self._sample_action(node)

        self.decision_id += 1
        self.last_action = sampled_action
        self.last_node = node

        return self._action_to_output(sampled_action)

    def _resolve_node(self, node: Node):
        node.board = card_tools.canonicalize_board(node.board)
        if self.decision_id == 0 and not is_hand_start_node(self.position, node):
            raise MidHandResumeError(
                f'First decision of the hand is not a start node '
                f'(street={node.street}, position={self.position}): the '
                f'per-hand solver state was lost and cannot be reconstructed.')
        if self.decision_id == 0 and self.position == Players.P1:
            self.current_player_range = self.starting_player_range.clone()
            self.resolving = self.first_node_resolving
            return

        assert not node.terminal
        assert node.current_player == self.position

        self._update_invariant(node)

        if node.street == settings.PREFLOP:
            cached = self._preflop_cache.get(self._preflop_cache_key(node))
            if cached is not None:
                self.resolving = cached
                return

        warm_mode, warm_range = self._get_warm_start(node)

        nn_value, final_nn_value = self._get_nn_values(node.street, node.board)
        # Turn/river have no NN boundary → solved exactly to showdown. Route them
        # through the parallel native C solver (hand-level), which runs the CFR-D
        # gadget + warm-start internally and keeps the worst-case turn re-solve
        # well under the play time budget. Preflop/flop keep the Python path
        # (depth-limited with an NN at the boundary; native has no NN support).
        exact_street = node.street in (settings.TURN, settings.RIVER)
        self.resolving = Resolving(force_hand_level=exact_street,
                                   use_native=exact_street)
        self.resolving.resolve(
            node,
            self.current_player_range,
            self.current_opponent_cfvs_bound,
            nn_value=nn_value,
            final_nn_value=final_nn_value,
            warm_start_mode=warm_mode,
            warm_start_range=warm_range,
        )

        if node.street == settings.PREFLOP:
            self._preflop_cache.put(self._preflop_cache_key(node), self.resolving)

    def _get_warm_start(self, node: Node):
        """Determine warm-start mode and range for the current re-solve.

        Paper supplement, "Opponent range warm-start":
        - Conservative (second-to-act): blend estimated range with uniform
        - Aggressive (first-to-act after opponent only checked/called):
          with prob b use estimated range directly, (1-b) uniform + gadget
        """
        if self.current_opponent_range_estimate is None:
            return 'none', None

        street_changed = (self.last_node is not None
                          and self.last_node.street != node.street)
        if not street_changed:
            return 'none', None

        # self.current_opponent_range_estimate is Resolving.get_opponent_range()
        # from the previous street's solve: the CFR-D gadget's play_strategy,
        # already a per-hand follow-through PROBABILITY in [0, 1] (not a
        # distribution). Only the board mask changes across a street
        # transition, so project onto the new board's valid hands and leave
        # every surviving value at its original magnitude. Normalizing it to
        # sum to 1 (the old card_tools.normalize_range call) is what silently
        # destroyed the confidence information: it made every uniform-looking
        # estimate collapse to the same ~1/n_valid scale regardless of whether
        # the opponent was actually continuing with 5% or 95% of hands.
        mask = card_tools.get_possible_hand_indexes(node.board)
        warm_range = self.current_opponent_range_estimate * mask

        # Warm-start only triggers after a street change, so we are always
        # on flop/turn/river here.  Post-flop, P2 (BB) acts first in the round.
        # Paper supplement p.9: first-to-act → aggressive, second → conservative.
        is_first_to_act = (node.current_player == Players.P2)
        if is_first_to_act:
            return 'aggressive', warm_range
        else:
            return 'conservative', warm_range

    def _update_invariant(self, node: Node):
        if self.last_node is not None and self.last_node.street != node.street:
            assert self.last_node.street < node.street
            self.current_opponent_cfvs_bound = self.resolving.get_chance_action_cfv(
                self.last_action, node.board
            )
            self.current_player_range = card_tools.normalize_range(
                node.board, self.current_player_range
            )

        elif self.decision_id == 0:
            assert self.position == Players.P2
            self.current_player_range = self.starting_player_range.clone()
            self.current_opponent_cfvs_bound = self.starting_cfvs_p1.clone()

    def _sample_action(self, node: Node) -> int:
        possible_actions = self.resolving.get_possible_actions()

        hand_strategy = torch.zeros(
            len(possible_actions),
            dtype=settings.dtype, device=settings.device)

        for i, action in enumerate(possible_actions):
            strategy = self.resolving.get_action_strategy(action)
            hand_strategy[i] = strategy[self.hand_index]

        strat_sum = hand_strategy.sum()
        if strat_sum > 1e-6:
            hand_strategy /= strat_sum
        else:
            hand_strategy.fill_(1.0 / len(possible_actions))

        cumsum = hand_strategy.cumsum(dim=0)
        r = torch.rand(1).item()
        action_idx = int((cumsum > r).float().argmax().item())
        sampled_action = possible_actions[action_idx]

        self.current_opponent_cfvs_bound = self.resolving.get_action_cfv(sampled_action)
        self.current_opponent_range_estimate = self.resolving.get_opponent_range()

        action_strategy = self.resolving.get_action_strategy(sampled_action)
        self.current_player_range = self.current_player_range * action_strategy
        range_sum = self.current_player_range.sum()
        if range_sum > 1e-9:
            self.current_player_range /= range_sum

        return sampled_action

    @staticmethod
    def _action_to_output(action: int) -> dict:
        if action == Actions.fold:
            return {'action': 'fold'}
        elif action == Actions.ccall:
            return {'action': 'call'}
        else:
            return {'action': 'raise', 'raise_amount': action}
