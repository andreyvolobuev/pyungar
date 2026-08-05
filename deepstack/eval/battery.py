"""A fixed set of spots whose action frequencies are recorded and diffed.

Head-to-head chip results over the hand counts a laptop can play are noise
(the audit measured the same bot swinging from -1900 to +12600 mbb/hand on
identical settings). This battery is the fast half of the acceptance gate: it
cannot prove the bot is strong, but it catches gross regressions in seconds
and pins the specific defects the audit found.

ANCHORS are upper bounds taken from that audit. They are not equilibrium
values — they are "this measurably got worse" tripwires.
"""

import torch

from deepstack import settings
from deepstack.settings import Players, Actions
from deepstack.cards import card_tools

_FLOP = 'Kd8s3h'
_TURN = 'Kd8s3h2c'


def _action_key(action: int) -> str:
    if action == Actions.fold:
        return 'fold'
    if action == Actions.ccall:
        return 'call'
    return f'raise:{int(action)}'


def raise_state(step: dict) -> tuple:
    """-> (last_full_raise_size, acted_since_last_full_raise) for one step.

    Every node the battery resolves needs the no-limit raise-legality state,
    or it silently gets Node()'s defaults (min raise = one big blind, nobody
    has acted) and the measured spot is not the spot that was declared. The
    state is DERIVED from the step's own public state rather than declared
    separately, so a step cannot drift out of sync with its own bets.

    Rules, matching game_manager.GameState:
      * unequal bets — someone has an outstanding raise. Its size is the gap,
        and it reset the acted flags before marking the raiser. Only the LAST
        raise matters, so this is exact for any number of preceding FULL
        raises. A short all-in in the line would not be: such a spot must
        declare 'last_full_raise' / 'acted' explicitly (neither exists today).
      * equal bets — nothing is owed; only "who has already acted" matters,
        which is the first `num_actions` players in this street's order (P1
        first preflop, P2 after).
      * preflop blinds are posts, not raises.
    """
    if 'last_full_raise' in step or 'acted' in step:
        return (float(step.get('last_full_raise', settings.big_blind)),
                [bool(x) for x in step.get('acted', (False, False))])

    bets = list(step['bets'])
    street = step['street']
    blinds = (street == settings.PREFLOP
              and bets == [settings.small_blind, settings.big_blind])

    if not blinds and bets[0] != bets[1]:
        acted = [False, False]
        acted[0 if bets[0] > bets[1] else 1] = True
        return float(max(bets) - min(bets)), acted

    first = 0 if street == settings.PREFLOP else 1  # index 0 = P1
    acted = [False, False]
    for i in range(int(step['num_actions'])):
        acted[(first + i) % 2] = True
    return float(settings.big_blind), acted


def action_frequencies(resolving, player_range: torch.Tensor) -> dict:
    """Range-weighted probability of each action at the resolved root.

    The per-hand strategy is what the solver returns; weighting it by the
    player's own range is what turns it into "how often does this bot fold
    here", which is the only form comparable across runs.
    """
    strategy = resolving.resolve_results['strategy']
    weights = player_range / player_range.sum().clamp(min=1e-9)
    freq = (strategy * weights.unsqueeze(0)).sum(dim=1)
    return {_action_key(a): float(v)
            for a, v in zip(resolving.get_possible_actions(), freq.tolist())}


# Each spot: the bot's seat, its hole cards, the forced decisions it must be
# walked through first, and the decision to measure. Every step carries its
# own public state because the line crosses streets — continual re-solving
# updates different invariants depending on whether the street changed, so a
# step cannot be described by its action alone.
#
# 'hole' is INERT for the reported metric: action_frequencies weights the
# strategy by the whole player range, and hand_index is read only by
# _sample_action, which the battery never calls. It exists because
# start_new_hand requires a hand. Changing it will not move any number here —
# that is not evidence of "no regression".
#
# 'preflop raise to 300' means the bot (BB) raised a limp; the opponent
# calling it is what produces the flop states below.
_PRE_LIMP = {'board': '', 'bets': [100, 100],
             'street': settings.PREFLOP, 'num_actions': 1}
_FLOP_OPEN = {'board': _FLOP, 'bets': [300, 300],
              'street': settings.FLOP, 'num_actions': 0}

SPOTS = [
    {
        'name': 'sb_open',
        'position': Players.P1,
        'hole': 'AsKd',
        'line': [],
        'decision': {'board': '', 'bets': [50, 100],
                     'street': settings.PREFLOP, 'num_actions': 0},
    },
    {
        'name': 'bb_vs_limp',
        'position': Players.P2,
        'hole': 'AsKd',
        'line': [],
        'decision': dict(_PRE_LIMP),
    },
    {
        'name': 'bb_flop_first_to_act',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300)],
        'decision': dict(_FLOP_OPEN),
    },
    {
        # Opponent bets 300 into 600: half pot.
        'name': 'bb_flop_vs_half_pot',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _FLOP, 'bets': [600, 300],
                     'street': settings.FLOP, 'num_actions': 1},
    },
    {
        # Opponent bets 1500 into 600: two and a half pots.
        'name': 'bb_flop_vs_overbet',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _FLOP, 'bets': [1800, 300],
                     'street': settings.FLOP, 'num_actions': 1},
    },
    {
        # Flop checked through, so the turn opens at the same bets.
        'name': 'bb_turn_first_to_act',
        'position': Players.P2,
        'hole': '7h6h',
        'line': [dict(_PRE_LIMP, action=300),
                 dict(_FLOP_OPEN, action=Actions.ccall)],
        'decision': {'board': _TURN, 'bets': [300, 300],
                     'street': settings.TURN, 'num_actions': 0},
    },
]

# spot name -> (metric key, upper bound). Sources, all from the 2026-08-05
# audit of the pre-fix bot:
#   sb_open fold 8.3 %       — solved HUNL 200bb folds ~0 % from the SB
#   half-pot fold 37.7 %     — pure-bluff indifference is 300/900 = 33.3 %
#   overbet fold 75.0 %      — pure-bluff indifference is 1500/2100 = 71.4 %
ANCHORS = {
    'sb_open': ('fold', 0.010),
    'bb_flop_vs_half_pot': ('fold', 0.340),
    'bb_flop_vs_overbet': ('fold', 0.720),
}
