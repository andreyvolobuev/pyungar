"""The warm-start range must live on the gadget's scale, not the range's.

CFRDGadget.compute_opponent_range returns a per-hand follow-through
probability: "always follow" is 1.0 per valid hand. The estimate handed to
warm start is a distribution over hands (sums to 1, ~0.00085 per hand).
Blending them unscaled made the estimate contribute nothing.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.solver import lookahead


def test_uniform_estimate_maps_to_always_follow():
    board = card_tools.string_to_board('Kd8s3h')
    mask = card_tools.get_possible_hand_indexes(board)
    uniform = card_tools.get_uniform_range(board)

    scaled = lookahead._to_follow_through_units(uniform, board)

    assert torch.allclose(scaled, mask, atol=1e-4), (
        f'uniform estimate must become all-ones on valid hands, '
        f'got max={scaled.max().item()}')


def test_blocked_hands_stay_zero():
    board = card_tools.string_to_board('Kd8s3h')
    mask = card_tools.get_possible_hand_indexes(board)
    uniform = card_tools.get_uniform_range(board)

    scaled = lookahead._to_follow_through_units(uniform, board)

    assert scaled[mask == 0].abs().max().item() == 0.0


def test_concentrated_estimate_clamped_to_probability():
    board = card_tools.string_to_board('Kd8s3h')
    estimate = torch.zeros(card_tools.HAND_COUNT,
                           dtype=settings.dtype, device=settings.device)
    valid = torch.nonzero(
        card_tools.get_possible_hand_indexes(board)).flatten()
    estimate[valid[0]] = 1.0  # all mass on a single hand

    scaled = lookahead._to_follow_through_units(estimate, board)

    assert scaled.max().item() <= 1.0 + 1e-6
    assert scaled[valid[0]].item() > 0.99


def test_aggressive_warm_start_reconstructs_a_real_range():
    """Regression: the reconstructed opponent range topped out at ~0.10.

    Solved on the river so the test needs no neural network and stays fast.
    """
    from deepstack.solver.resolving import Resolving
    from deepstack.solver.tree_builder import Node
    from deepstack.settings import Players

    board = card_tools.string_to_board('Kd8s3h2c9d')
    node = Node()
    node.board = board
    node.street = settings.RIVER
    node.current_player = Players.P2
    node.bets = torch.tensor([600.0, 600.0], dtype=settings.dtype,
                             device=settings.device)
    node.num_actions_this_round = 0

    player_range = card_tools.get_uniform_range(board)
    opponent_cfvs = torch.zeros(card_tools.HAND_COUNT,
                                dtype=settings.dtype, device=settings.device)

    resolving = Resolving(force_hand_level=True, use_native=False)
    resolving.resolve(node, player_range, opponent_cfvs,
                      warm_start_mode='aggressive',
                      warm_start_range=card_tools.get_uniform_range(board))

    opponent_range = resolving.get_opponent_range()
    assert opponent_range.max().item() > 0.5, (
        f'opponent range collapsed to {opponent_range.max().item():.3f}; '
        f'warm start is still being blended in distribution units')
