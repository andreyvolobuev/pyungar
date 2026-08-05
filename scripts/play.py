#!/usr/bin/env python3
"""Play at the terminal: you against the bot, or the bot against itself.

Run from the deepstack_nlhe/ directory (settings paths are relative):

    python scripts/play.py --mode human --hands 10
    python scripts/play.py --mode selfplay --hands 100

For a browser table instead, see scripts/run_web_ui.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack.play.game_manager import main

if __name__ == '__main__':
    main()
