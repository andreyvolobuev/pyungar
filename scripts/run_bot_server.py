#!/usr/bin/env python3
"""Multi-table poker bot service entrypoint.

Run from the deepstack_nlhe/ directory (settings paths are relative):

    python scripts/run_bot_server.py                   # real models
    python scripts/run_bot_server.py --host 0.0.0.0 --auth-token S
    python scripts/run_bot_server.py --models mock     # real solver, mock nets
    python scripts/run_bot_server.py --engine random   # instant random answers

Protocol: POST /v1/decision with the full hand history in bot chips
(SB=50, BB=100, stack=20000); see deepstack/services/bot/schemas.py.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uvicorn

from deepstack.services.bot.app import create_app
from deepstack.services.bot.config import ServerConfig


def parse_args() -> ServerConfig:
    defaults = ServerConfig()
    p = argparse.ArgumentParser(description='DeepStack NLHE bot service')
    p.add_argument('--host', default=defaults.host)
    p.add_argument('--port', type=int, default=defaults.port)
    p.add_argument('--engine', choices=['deepstack', 'random'],
                   default=defaults.engine,
                   help='deepstack (default) or random legal actions (dev)')
    p.add_argument('--models', choices=['real', 'mock'], default=defaults.models,
                   help='real (default): checkpoints from data/models/; '
                        'mock: random-weight nets, no training needed (dev)')
    p.add_argument('--max-parallel-solves', type=int,
                   default=defaults.max_parallel_solves,
                   help='global cap on concurrent solves (raise on a GPU box)')
    p.add_argument('--auth-token', default=defaults.auth_token,
                   help='require "Authorization: Bearer <token>" '
                        '(default: $BOT_AUTH_TOKEN or none)')
    p.add_argument('--idle-ttl', type=float, default=defaults.idle_ttl_s,
                   help='seconds before an inactive table session is dropped')
    p.add_argument('--cfr-iters', default=defaults.cfr_iters,
                   help="CFR iteration override, e.g. '800' or 'turn=500'")
    p.add_argument('--no-compile', action='store_true',
                   help='skip torch.compile for faster startup')
    p.add_argument('--seed', type=int, default=None,
                   help='seed for the random engine (testing)')
    args = p.parse_args()

    return ServerConfig(
        host=args.host, port=args.port, engine=args.engine, models=args.models,
        max_parallel_solves=args.max_parallel_solves, auth_token=args.auth_token,
        idle_ttl_s=args.idle_ttl, cfr_iters=args.cfr_iters,
        compile_net=not args.no_compile, random_seed=args.seed)


def main():
    config = parse_args()
    app = create_app(config)  # loads models once; may take a while
    print(f'Bot service ready: engine={config.engine} '
          f'http://{config.host}:{config.port}/v1')
    uvicorn.run(app, host=config.host, port=config.port, workers=1,
                log_level='info')


if __name__ == '__main__':
    main()
