#!/usr/bin/env python3
"""Measure the bot on the fixed battery; write or diff a JSON baseline.

    PYTHONPATH=. venv/bin/python scripts/run_battery.py --out baseline.json
    PYTHONPATH=. venv/bin/python scripts/run_battery.py --compare baseline.json

Walks a fresh ContinualResolving through each spot's forced line so the
per-hand invariants (player range, opponent CFV bound) are the ones real play
would produce, then records the range-weighted action frequencies at the
measured decision.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ===== TEMPORARY EXPERIMENT (revert me) =====================================
# The battery is a diff instrument with a 0.02 reporting threshold, so it must
# be bit-reproducible. On MPS it is not: scatter_add_ (the hand->bucket range
# aggregation in lookahead/next_round_value/auxiliary_value) accumulates with
# atomics, so its reduction order varies per launch. Measured: ~5e-7 per call
# in, 2.2e-2 out on bb_flop_first_to_act. CPU has no such op. settings.device
# is chosen at import time, so this has to precede the deepstack imports.
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')
# ===== END TEMPORARY EXPERIMENT ============================================

from deepstack.cards import card_tools
from deepstack.eval import battery
from deepstack.play.player import DeepStackPlayer


def _forced(resolver, node, action):
    """Resolve, then apply a chosen action, keeping the invariants intact."""
    node.board = card_tools.canonicalize_board(node.board)
    resolver._resolve_node(node)
    resolver.current_opponent_cfvs_bound = resolver.resolving.get_action_cfv(action)
    resolver.current_opponent_range_estimate = resolver.resolving.get_opponent_range()
    strategy = resolver.resolving.get_action_strategy(action)
    resolver.current_player_range = resolver.current_player_range * strategy
    total = resolver.current_player_range.sum()
    if total > 1e-9:
        resolver.current_player_range /= total
    resolver.decision_id += 1
    resolver.last_action = action
    resolver.last_node = node


def _node(bot, spot, step):
    board = [card_tools.string_to_card(step['board'][i:i + 2])
             for i in range(0, len(step['board']), 2)]
    # Raise legality is derived from the step's own declared state. Leaving it
    # at Node()'s defaults moves the measured frequencies by only 1.8e-5
    # today, but the battery's whole value is comparability across runs, and
    # it would drift the moment a short-all-in spot or smaller bet sizings
    # land — silently, since every number would still look plausible.
    last_full_raise, acted = battery.raise_state(step)
    return bot._build_node(
        board=board,
        bets=step['bets'],
        street=step['street'],
        current_player=spot['position'],
        num_actions_this_round=step['num_actions'],
        last_full_raise_size=last_full_raise,
        acted_since_last_full_raise=acted)


def _measure(bot, spot):
    hole = [card_tools.string_to_card(spot['hole'][i:i + 2])
            for i in (0, 2)]
    bot.start_new_hand(spot['position'], hole)
    resolver = bot.resolver

    # Each forced step carries its own public state, so a line that crosses
    # streets updates the same invariants real play would.
    for step in spot['line']:
        _forced(resolver, _node(bot, spot, step), step['action'])

    node = _node(bot, spot, spot['decision'])
    node.board = card_tools.canonicalize_board(node.board)
    resolver._resolve_node(node)
    return battery.action_frequencies(resolver.resolving,
                                      resolver.current_player_range)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', help='Write results here as JSON.')
    p.add_argument('--compare', help='Diff against a previous JSON file.')
    args = p.parse_args()

    bot = DeepStackPlayer(load_models=True)
    results = {}
    for spot in battery.SPOTS:
        t0 = time.time()
        results[spot['name']] = _measure(bot, spot)
        print(f"{spot['name']:<26} [{time.time() - t0:5.1f}s] "
              + '  '.join(f'{k}={v:.3f}'
                          for k, v in results[spot['name']].items()))

    violations = []
    for name, (key, bound) in battery.ANCHORS.items():
        value = results.get(name, {}).get(key)
        if value is not None and value > bound:
            violations.append(f'  {name}.{key} = {value:.3f} > {bound:.3f}')

    if args.compare:
        with open(args.compare) as handle:
            before = json.load(handle)
        print('\n--- diff vs baseline ---')
        for name, after in results.items():
            for key, value in after.items():
                old = before.get(name, {}).get(key)
                if old is None:
                    print(f'  {name}.{key}: (new) {value:.3f}')
                elif abs(value - old) >= 0.02:
                    print(f'  {name}.{key}: {old:.3f} -> {value:.3f} '
                          f'({value - old:+.3f})')

    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(results, handle, indent=2, sort_keys=True)
        print(f'\nwrote {args.out}')

    if violations:
        print('\nANCHOR VIOLATIONS:')
        print('\n'.join(violations))
        raise SystemExit(1)
    print('\nall anchors satisfied')


if __name__ == '__main__':
    main()
