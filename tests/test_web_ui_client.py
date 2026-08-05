"""Run the browser-side render tests as part of the normal suite.

The client is where every UI defect in this feature has lived, so its tests run
with everything else rather than by hand. They need node; without it the suite
says so instead of quietly skipping the only coverage the frontend has.
"""

import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, 'test_web_ui_client.js')


@pytest.mark.skipif(shutil.which('node') is None,
                    reason='node is not installed; frontend tests cannot run')
def test_browser_render_logic():
    result = subprocess.run([shutil.which('node'), SCRIPT],
                            capture_output=True, text=True, timeout=120)
    sys.stdout.write(result.stdout)
    sys.stdout.write(result.stderr)
    assert result.returncode == 0, 'browser render tests failed (output above)'
