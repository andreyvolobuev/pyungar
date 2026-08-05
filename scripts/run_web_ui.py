#!/usr/bin/env python3
"""Web UI for playing against the bot. Run it next to the bot service:

    python scripts/run_bot_server.py   # terminal 1 — the solver, :8777
    python scripts/run_web_ui.py       # terminal 2 — this UI, :8080

Then open http://127.0.0.1:8080. The UI owns the game (dealing, betting,
showdown, chips) and asks the bot for its decisions over the same public
/v1/decision protocol any client would use. Nothing here touches the solver.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn

from deepstack.services.webui.app import create_app


def parse_args():
    p = argparse.ArgumentParser(description='DeepStack NLHE web UI')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--bot-url', default=os.environ.get('BOT_URL',
                                                       'http://127.0.0.1:8777'),
                   help='base URL of bot_server.py (default: %(default)s)')
    p.add_argument('--bot-token', default=os.environ.get('BOT_AUTH_TOKEN') or None,
                   help='bearer token, if the bot service requires one')
    p.add_argument('--timeout', type=float, default=600.0,
                   help='seconds to wait for one bot decision')
    p.add_argument('--no-warmup', action='store_true',
                   help='skip the startup solve of the standard preflop '
                        'openings (they will then cost 20-30s each at the table)')
    return p.parse_args()


def main():
    args = parse_args()
    app = create_app(bot_url=args.bot_url, auth_token=args.bot_token,
                     timeout=args.timeout, warm=not args.no_warmup)
    print(f'Web UI on http://{args.host}:{args.port}  (bot at {args.bot_url})')
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level='info')


if __name__ == '__main__':
    main()
