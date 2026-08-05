#!/usr/bin/env python3
"""Connect the bot to an ACPC dealer.

Run from the deepstack_nlhe/ directory (settings paths are relative):

    python scripts/run_acpc_client.py --server localhost --port 48777
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepstack.play.acpc_client import main

if __name__ == '__main__':
    main()
