"""Capture pristine CFR settings before any test module modifies them.

This module must be imported before any test module that modifies settings.
pytest's conftest.py imports this first to ensure the snapshot is pristine.
Test modules import this to restore to pristine values in teardown_module.

Python caches module imports, so this snapshot is taken exactly once, before
any test module's import-time modifications run.
"""

from deepstack import settings

# Capture pristine defaults at import time, before any test module modifies them.
# This runs exactly once, before any test module's import-time code.
PRISTINE_CFR_ITERS = dict(settings.cfr_iters)
PRISTINE_CFR_SKIP_ITERS = dict(settings.cfr_skip_iters)
