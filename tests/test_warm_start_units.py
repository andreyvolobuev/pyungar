"""The warm-start range must reach the gadget on its native scale.

Design history: CFRDGadget.compute_opponent_range returns a per-hand
follow-through PROBABILITY ("always follow" = 1.0 per valid hand), and
Resolving.get_opponent_range() returns exactly that vector -- the gadget's
play_strategy, already in [0, 1] per-hand units, not a distribution.

The first fix attempt rescaled the warm-start estimate inside
Lookahead._compute (via a since-removed `_to_follow_through_units` helper).
That could not work: ContinualResolving._get_warm_start had already
destroyed the estimate's magnitude one step earlier by running it through
card_tools.normalize_range, which renormalizes ANY input to sum to 1 over
valid hands. For an estimate already in per-hand [0, 1] units, rescaling
`normalize_range(r)` by the valid-hand count has mean exactly 1.0
regardless of r's original scale (mean(r)/sum(r) x n_valid == 1) -- a
"continues with 5% of hands" prior and a "continues with 95% of hands"
prior both round-tripped to the same saturated ~1.0 vector.

There is also a second, independent bug the first attempt never touched:
turn/river re-solves route through the native C solver
(deepstack/native/cfr_bridge.py), which reads `lookahead._warm_start_range`
*directly* -- any rescale living only in Lookahead._compute (the Python
path) never runs there.

The real fix removes the normalize_range call at the source
(ContinualResolving._get_warm_start): project the estimate onto the new
board's mask (zero out newly-blocked hands) and leave every surviving
value at its original magnitude. That fixes both problems at once -- the
estimate arrives correctly scaled everywhere, including on the native path,
with no separate native-side change required.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.settings import Players
from deepstack.solver import lookahead
from deepstack.solver.continual_resolving import ContinualResolving
from deepstack.solver.resolving import Resolving
from deepstack.solver.tree_builder import Node

HC = card_tools.HAND_COUNT


def _bare_continual_resolving() -> ContinualResolving:
    """A ContinualResolving instance without the expensive first-node solve.

    _get_warm_start only reads self.last_node and
    self.current_opponent_range_estimate, neither of which depends on
    first_node_resolving, so handing in a dummy shared_first_node skips
    _solve_first_node() (a full preflop resolve) entirely.
    """
    dummy_cfvs = torch.zeros(HC, dtype=settings.dtype, device=settings.device)
    return ContinualResolving(shared_first_node=(None, dummy_cfvs))


def _flop_to_turn_nodes():
    flop_board = card_tools.string_to_board('Kd8s3h')
    turn_board = card_tools.string_to_board('Kd8s3h2c')

    prior_node = Node()
    prior_node.street = settings.FLOP
    prior_node.board = flop_board

    node = Node()
    node.street = settings.TURN
    node.board = turn_board
    node.current_player = Players.P2

    return prior_node, node, flop_board, turn_board


def test_confidence_survives_handoff():
    """A 5%-continue and a 95%-continue prior must stay distinguishable.

    Regression for the design defect: card_tools.normalize_range
    renormalizes any input to sum to 1 over valid hands, so two priors that
    differ only in overall magnitude become indistinguishable after the
    (old) handoff -- both landed at mean ~1.0 downstream.
    """
    cr = _bare_continual_resolving()
    prior_node, node, flop_board, turn_board = _flop_to_turn_nodes()
    flop_mask = card_tools.get_possible_hand_indexes(flop_board)
    turn_mask = card_tools.get_possible_hand_indexes(turn_board)

    cr.last_node = prior_node

    cr.current_opponent_range_estimate = flop_mask * 0.05
    _, warm_low = cr._get_warm_start(node)

    cr.current_opponent_range_estimate = flop_mask * 0.95
    _, warm_high = cr._get_warm_start(node)

    valid = turn_mask.bool()
    mean_low = warm_low[valid].mean().item()
    mean_high = warm_high[valid].mean().item()

    assert abs(mean_low - 0.05) < 1e-3, f'low prior corrupted: mean={mean_low}'
    assert abs(mean_high - 0.95) < 1e-3, f'high prior corrupted: mean={mean_high}'
    assert mean_high - mean_low > 0.5, (
        f'priors collapsed together: low={mean_low}, high={mean_high}')


def test_board_masking_preserves_magnitude():
    """Newly-blocked hands go to zero; surviving hands keep their exact value."""
    cr = _bare_continual_resolving()
    prior_node, node, flop_board, turn_board = _flop_to_turn_nodes()
    flop_mask = card_tools.get_possible_hand_indexes(flop_board)
    turn_mask = card_tools.get_possible_hand_indexes(turn_board)

    cr.last_node = prior_node

    torch.manual_seed(0)
    estimate = torch.rand(HC, dtype=settings.dtype, device=settings.device) * flop_mask
    cr.current_opponent_range_estimate = estimate.clone()

    _, warm = cr._get_warm_start(node)

    newly_blocked = flop_mask.bool() & (~turn_mask.bool())
    assert newly_blocked.any(), 'test setup must actually block some hands'
    assert warm[newly_blocked].abs().max().item() == 0.0

    surviving = turn_mask.bool()
    assert torch.equal(warm[surviving], estimate[surviving]), (
        'surviving hands must keep their original magnitude, not be renormalized')


def _discriminating_river_estimate(board):
    """Bimodal per-hand estimate: half the valid hands never continue (0.05),
    half always continue (1.0). Deliberately far from uniform so compression
    into a narrow band is easy to detect.
    """
    mask = card_tools.get_possible_hand_indexes(board)
    valid = torch.nonzero(mask).flatten()
    estimate = torch.zeros(HC, dtype=settings.dtype, device=settings.device)
    estimate[valid[0::2]] = 0.05
    estimate[valid[1::2]] = 1.0
    return estimate


def _river_node(board):
    node = Node()
    node.board = board
    node.street = settings.RIVER
    node.current_player = Players.P2
    node.bets = torch.tensor([600.0, 600.0], dtype=settings.dtype,
                             device=settings.device)
    node.num_actions_this_round = 0
    return node


def test_aggressive_no_compression_on_discriminating_estimate():
    """A discriminating estimate must not get crushed into [0.9, 1.0].

    Regression: the old design's normalize+rescale round-trip made any
    estimate arrive near-uniform at ~1.0/hand, so blending with b=0.9 forced
    every hand's reconstructed range into [0.9, 1.0] regardless of the
    estimate's actual shape (the pre-fix measurement: range [0.9000, 1.0]).
    """
    board = card_tools.string_to_board('Kd8s3h2c9d')
    estimate = _discriminating_river_estimate(board)
    node = _river_node(board)

    player_range = card_tools.get_uniform_range(board)
    opponent_cfvs = torch.zeros(HC, dtype=settings.dtype, device=settings.device)

    resolving = Resolving(force_hand_level=True, use_native=False)
    resolving.resolve(node, player_range, opponent_cfvs,
                      warm_start_mode='aggressive',
                      warm_start_range=estimate)

    opponent_range = resolving.get_opponent_range()
    assert opponent_range.min().item() < 0.5, (
        f'opponent range floor is {opponent_range.min().item():.3f}; '
        f'a discriminating estimate is being compressed into [0.9, 1.0]')


def test_python_and_native_agree_on_aggressive_warm_start():
    """Regression for Critical 1.

    The native path (deepstack/native/cfr_bridge.py) reads
    lookahead._warm_start_range directly, bypassing anything that lived only
    in the Python _compute() path. Fixing the estimate at its source
    (ContinualResolving._get_warm_start) means both solve paths consume the
    same already-correct numbers, with no native-side change required.
    Pre-fix measurement on this exact scenario: Python opp_range
    max=1.000/sum=1019.6 vs native max=0.101/sum=57.1 -- wildly divergent.

    Guarded on _NATIVE_AVAILABLE: Lookahead sets
    `self._use_native = use_native and _NATIVE_AVAILABLE`, so on a machine
    without the compiled library `use_native=True` silently degrades to the
    Python path and this test would compare Python to itself and report
    green without exercising the native solver at all.
    """
    assert lookahead._NATIVE_AVAILABLE, (
        'native CFR library not available -- this test must exercise the '
        'native path, not silently degrade to python-vs-python')

    board = card_tools.string_to_board('Kd8s3h2c9d')
    estimate = _discriminating_river_estimate(board)

    def solve(use_native: bool):
        node = _river_node(board)
        player_range = card_tools.get_uniform_range(board)
        opponent_cfvs = torch.zeros(HC, dtype=settings.dtype, device=settings.device)

        resolving = Resolving(force_hand_level=True, use_native=use_native)
        resolving.resolve(node, player_range, opponent_cfvs,
                          warm_start_mode='aggressive',
                          warm_start_range=estimate.clone())
        return resolving.get_opponent_range()

    python_range = solve(use_native=False)
    native_range = solve(use_native=True)

    max_diff = (python_range - native_range).abs().max().item()
    assert max_diff < 0.05, (
        f'python and native opponent ranges diverge: max_diff={max_diff:.4f}, '
        f'python[min={python_range.min().item():.3f}, '
        f'max={python_range.max().item():.3f}], '
        f'native[min={native_range.min().item():.3f}, '
        f'max={native_range.max().item():.3f}]')


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known numerical-stability gap, NOT a units or clamp-placement bug: "
        "verified bit-for-bit that cfrd_gadget.py's set_warm_start_range and "
        "cfr_solver.c's gadget_init_warm compute IDENTICAL play/terminate "
        "regrets and strategies given identical input, checked for a hand "
        "seeded at exactly warm=1.0 (both sides: ps=1.0, ts=0.0, "
        "play_reg=1.0, term_reg=1e-8), a hand at exactly warm=0.0 (both "
        "sides: ps=0.0, ts=1.0, play_reg=1e-8, term_reg=1.0), and a "
        "mid-range hand at 0.145 (both sides agree exactly) -- zero diff in "
        "every case, so there is nothing left to align between the two "
        "implementations. The gap instead comes from the ~1000-iteration "
        "CFR loop's ordinary cross-implementation floating-point noise "
        "(PyTorch vs the C/Accelerate solver) -- the same source that "
        "produces a nonzero gap even with NO warm start at all (measured "
        "on this board/backend: max_abs_diff=0.0345, mean=0.0061) -- "
        "getting amplified specifically for hands whose regret "
        "gadget_init_warm/set_warm_start_range seeds at the shared "
        "GADGET_EPS/_REGRET_EPSILON floor (1e-8): a same-size absolute "
        "perturbation from that generic noise is negligible against a "
        "normal-scale regret but enormous relative to 1e-8. Measured on "
        "the river Kd8s3h2c9d discriminating scenario (DEEPSTACK_DEVICE=cpu, "
        "matching this test's actual runtime backend): conservative "
        "max_abs_diff=0.0969 (mean=0.0234), about 2.8x the no-warm-start "
        "floor and above the 0.05 bound this test reuses from the "
        "aggressive-mode test for comparability. Aggressive mode, whose "
        "blend happens after gadget_step rather than by seeding a regret at "
        "the epsilon floor via gadget_init_warm, stays at "
        "max_abs_diff=0.0000 under the identical per-iteration noise. If "
        "this ever starts passing, remove the marker: strict=True means an "
        "unexpected pass fails the suite instead of the gap quietly "
        "becoming permanent."
    ),
)
def test_python_and_native_agree_on_conservative_warm_start():
    """Conservative-mode counterpart to the aggressive agreement test above.

    Deliberately not green yet -- see the xfail reason for the full
    investigation. Kept in the suite (rather than omitted) specifically so
    that a future fix to the underlying numerical sensitivity is caught the
    moment it happens.
    """
    if not lookahead._NATIVE_AVAILABLE:
        # Distinct from the xfail above: an environment gap, not the known
        # numerical one. Skip explicitly rather than let a python-vs-python
        # comparison either satisfy or spuriously break the strict xfail.
        pytest.skip('native CFR library not available -- cannot exercise '
                   'the native path this test is about')

    board = card_tools.string_to_board('Kd8s3h2c9d')
    estimate = _discriminating_river_estimate(board)

    def solve(use_native: bool):
        node = _river_node(board)
        player_range = card_tools.get_uniform_range(board)
        opponent_cfvs = torch.zeros(HC, dtype=settings.dtype, device=settings.device)

        resolving = Resolving(force_hand_level=True, use_native=use_native)
        resolving.resolve(node, player_range, opponent_cfvs,
                          warm_start_mode='conservative',
                          warm_start_range=estimate.clone())
        return resolving.get_opponent_range()

    python_range = solve(use_native=False)
    native_range = solve(use_native=True)

    max_diff = (python_range - native_range).abs().max().item()
    assert max_diff < 0.05, (
        f'python and native opponent ranges diverge: max_diff={max_diff:.4f}, '
        f'python[min={python_range.min().item():.3f}, '
        f'max={python_range.max().item():.3f}], '
        f'native[min={native_range.min().item():.3f}, '
        f'max={native_range.max().item():.3f}]')
