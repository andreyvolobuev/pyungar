"""pytest configuration.

This file is imported by pytest before any test module. It imports the
_cfr_settings_snapshot helper to ensure pristine defaults are captured
before any test module's import-time modifications run.
"""

import os
import sys

# Bootstrap sys.path for absolute imports, matching other test modules.
# conftest.py is in the tests/ directory, so we need to add the parent
# (repo root) to sys.path to allow `import tests.*` to work.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set device to CPU before importing settings, matching test modules.
# conftest.py is imported before any test module, so this ensures
# device is configured before _cfr_settings_snapshot runs.
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')

# Import the snapshot helper first, before any test module modifies settings.
# Python caches module imports, so this runs exactly once and captures
# pristine defaults before any test module is imported.
import tests._cfr_settings_snapshot  # noqa: F401
