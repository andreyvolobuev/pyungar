#!/usr/bin/env python3
"""REMOVED — use deepstack/eval/abstraction.py (via bench/abstraction_floor.py).

This file used to compute its own "within-bucket floor": it replaced each
hand's true CFV by its bucket's range-weighted mean and reported RMSE, R^2 and
an unweighted Huber over whatever turn_train_*.raw.pt it found first.

deepstack/eval/abstraction.py now measures the same quantity, but as the round
trip the solver actually performs (card values -> bucket values ->
broadcast back), pot-normalized, over the frozen held-out split, and reports
it alongside board coverage and cross-board consistency:

    PYTHONPATH=. venv/bin/python bench/abstraction_floor.py --street turn

The two never agreed exactly — different reduction, different weighting,
different sample selection — and two numbers both called "the floor" is how a
wrong decision gets made later. There is one now.
"""

raise SystemExit(__doc__)
