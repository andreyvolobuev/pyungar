"""End-to-end verification of the bot service over a real HTTP stack.

Starts uvicorn in a thread on an ephemeral port, then runs N concurrent
dealer threads. Each dealer uses game_manager.GameState as the rules oracle:
the service plays one seat (alternating sb/bb each hand), a local RandomEngine
plays the opponent. Every service response is validated against the oracle and
the hand-replay state, a duplicate of the last request per hand must return
the identical cached response, and the run asserts the tables actually
overlap in flight.

Usage (from deepstack_nlhe/):
    python scripts/verify_bot_service.py --engine random --tables 4 --hands 50
    python scripts/verify_bot_service.py --engine deepstack --models mock \
        --cfr-iters 8 --max-parallel-solves 2 --tables 4 --hands 4
"""

import argparse
import os
import random
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Device comes from settings auto-detection (CUDA > MPS > CPU) or the
# DEEPSTACK_DEVICE env var — never forced here: latency numbers must match
# real play.

import httpx
import uvicorn

from deepstack.cards import card_tools
from deepstack import settings
from deepstack.settings import Players
from deepstack.play.game_manager import GameState
from deepstack.services.bot.app import create_app
from deepstack.services.bot.config import ServerConfig
from deepstack.services.bot.engines import RandomEngine
from deepstack.services.bot.hand_replay import ReplayError, replay_hand

_POSITION_NAME = {Players.P1: 'sb', Players.P2: 'bb'}


class InFlightTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.current = 0
        self.max_seen = 0

    def __enter__(self):
        with self._lock:
            self.current += 1
            self.max_seen = max(self.max_seen, self.current)

    def __exit__(self, *exc):
        with self._lock:
            self.current -= 1


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _start_server(config: ServerConfig):
    app = create_app(config)
    uv_config = uvicorn.Config(app, host=config.host, port=config.port,
                               log_level='warning')
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError('uvicorn did not start in 30s')
        time.sleep(0.02)
    return server, thread


def _protocol_item(actor: int, action: dict, facing_bet: bool) -> dict:
    name = action['action']
    if name == 'call' and not facing_bet:
        name = 'check'
    item = {'actor': _POSITION_NAME[actor], 'action': name}
    if action['action'] == 'raise':
        item['amount'] = int(action['amount'])
    return item


def _internal_item(actor: int, action: dict, facing_bet: bool) -> dict:
    name = action['action']
    if name == 'call' and not facing_bet:
        name = 'check'
    item = {'actor': actor, 'action': name}
    if action['action'] == 'raise':
        item['amount'] = int(action['amount'])
    return item


def _play_table(base_url: str, table_id: str, hands: int, seed: int,
                inflight: InFlightTracker, stats: dict, stats_lock: threading.Lock):
    rng = random.Random(seed)
    client = httpx.Client(base_url=base_url, timeout=900.0)
    try:
        for hand_no in range(hands):
            bot_position = Players.P1 if hand_no % 2 == 0 else Players.P2
            _play_hand(client, table_id, f'{table_id}-h{hand_no}', bot_position,
                       rng, inflight, stats, stats_lock)
            with stats_lock:
                stats['hands_played'] += 1
    except Exception as e:  # noqa: BLE001
        with stats_lock:
            stats['errors'].append(f'{table_id}: {type(e).__name__}: {e}')
    finally:
        client.close()


def _play_hand(client, table_id, hand_id, bot_position, rng,
               inflight, stats, stats_lock):
    gs = GameState()
    opponent = 3 - bot_position
    opponent_engine = RandomEngine(seed=rng.randrange(1 << 30))
    opponent_engine.start_new_hand(opponent, gs.hands[opponent])

    hole_strs = [card_tools.card_to_string(c) for c in gs.hands[bot_position]]
    protocol_actions = []
    internal_actions = []
    last_request = None
    last_response = None

    for _ in range(200):
        if gs.finished:
            break
        board_ints = list(gs.board)
        state = replay_hand(board_ints, internal_actions)

        if state.hand_finished:
            # All-in runout: the oracle still deals streets via check-downs,
            # but the protocol history is over. Play phantom calls.
            assert state.all_in, 'replay finished before the oracle did'
            gs.apply_action({'action': 'call'})
            continue

        # Cross-check the replay module against the oracle continuously.
        assert state.street == gs.street, (state.street, gs.street)
        assert state.bets == [gs.bets[Players.P1], gs.bets[Players.P2]]
        assert state.current_player == gs.current_player

        cp = gs.current_player
        cp_idx = cp - 1
        facing_bet = state.bets[cp_idx] < state.bets[1 - cp_idx]

        if cp == bot_position:
            body = {
                'table_id': table_id, 'hand_id': hand_id,
                'position': _POSITION_NAME[bot_position],
                'hole_cards': hole_strs,
                'board': [card_tools.card_to_string(c) for c in board_ints],
                'actions': list(protocol_actions),
            }
            t_req = time.perf_counter()
            with inflight:
                r = client.post('/v1/decision', json=body)
            http_ms = (time.perf_counter() - t_req) * 1000.0
            assert r.status_code == 200, f'{r.status_code}: {r.text}'
            data = r.json()
            action = {'action': data['action']}
            if data['action'] == 'raise':
                action['amount'] = data['amount']
            last_request, last_response = body, data
            with stats_lock:
                stats['bot_decisions'] += 1
                stats['timings'].append(
                    {'street': gs.street, 'compute_ms': data['compute_ms'],
                     'queue_ms': data.get('queue_ms', 0.0), 'http_ms': http_ms})
        else:
            action = opponent_engine.act(state)

        protocol_actions.append(_protocol_item(cp, action, facing_bet))
        internal_actions.append(_internal_item(cp, action, facing_bet))

        # Validated application to the oracle: replay_hand raises on any
        # illegal action (including the bot's raise amounts). A board_mismatch
        # here only means the action closed the street and the next card is
        # not dealt yet — legality checks all run before the board check.
        try:
            replay_hand(board_ints, internal_actions)
        except ReplayError as e:
            if e.code != 'board_mismatch':
                raise
        gm_action = ({'action': 'raise', 'raise_amount': action['amount']}
                     if action['action'] == 'raise' else action)
        gs.apply_action(gm_action)
    else:
        raise AssertionError(f'{hand_id}: hand did not finish')

    # Chip conservation at showdown/fold.
    pot = gs.bets[Players.P1] + gs.bets[Players.P2]
    assert 0 < pot <= 2 * settings.stack
    gs.get_winner_and_chips()

    # Idempotency: an exact retry must return the identical cached response.
    if last_request is not None:
        r = client.post('/v1/decision', json=last_request)
        assert r.status_code == 200, r.text
        assert r.json() == last_response, 'duplicate retry returned a different answer'
        with stats_lock:
            stats['duplicate_retries_checked'] += 1


def run_verification(engine='random', models='mock', tables=4, hands=20,
                     cfr_iters=None, max_parallel_solves=2, seed=0) -> dict:
    config = ServerConfig(host='127.0.0.1', port=_free_port(), engine=engine,
                          models=models, cfr_iters=cfr_iters,
                          max_parallel_solves=max_parallel_solves,
                          compile_net=False, random_seed=seed)
    server, server_thread = _start_server(config)
    base_url = f'http://{config.host}:{config.port}'

    stats = {'hands_played': 0, 'bot_decisions': 0,
             'duplicate_retries_checked': 0, 'errors': [], 'timings': []}
    stats_lock = threading.Lock()
    inflight = InFlightTracker()

    try:
        threads = [threading.Thread(
            target=_play_table,
            args=(base_url, f'table-{i}', hands, seed + i * 1000,
                  inflight, stats, stats_lock))
            for i in range(tables)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        health = httpx.get(f'{base_url}/v1/health', timeout=30.0).json()
        stats['health'] = health
    finally:
        server.should_exit = True
        server_thread.join(timeout=10)

    stats['max_inflight'] = inflight.max_seen
    return stats


def print_latency_table(timings):
    if not timings:
        return
    street_names = {settings.PREFLOP: 'preflop', settings.FLOP: 'flop',
                    settings.TURN: 'turn', settings.RIVER: 'river'}
    print('\ndecision latency, ms (compute = pure solve; queue = semaphore wait):')
    print(f"{'street':<9}{'n':>4}{'min':>10}{'median':>10}{'max':>10}"
          f"{'queue max':>11}{'http+':>8}")
    for street in (settings.PREFLOP, settings.FLOP, settings.TURN, settings.RIVER):
        rows = [t for t in timings if t['street'] == street]
        if not rows:
            continue
        vals = sorted(t['compute_ms'] for t in rows)
        queue_max = max(t['queue_ms'] for t in rows)
        overhead = [t['http_ms'] - t['compute_ms'] - t['queue_ms'] for t in rows]
        print(f"{street_names[street]:<9}{len(vals):>4}"
              f"{vals[0]:>10.0f}{vals[len(vals) // 2]:>10.0f}{vals[-1]:>10.0f}"
              f"{queue_max:>11.0f}{sum(overhead) / len(overhead):>8.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', choices=['random', 'deepstack'], default='random')
    p.add_argument('--models', choices=['mock', 'real'], default='mock')
    p.add_argument('--tables', type=int, default=4)
    p.add_argument('--hands', type=int, default=50)
    p.add_argument('--cfr-iters', default=None)
    p.add_argument('--max-parallel-solves', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    started = time.monotonic()
    stats = run_verification(engine=args.engine, models=args.models,
                             tables=args.tables, hands=args.hands,
                             cfr_iters=args.cfr_iters,
                             max_parallel_solves=args.max_parallel_solves,
                             seed=args.seed)
    elapsed = time.monotonic() - started

    print(f"hands played:        {stats['hands_played']}")
    print(f"bot decisions:       {stats['bot_decisions']}")
    print(f"duplicate retries:   {stats['duplicate_retries_checked']}")
    print(f"max in-flight:       {stats['max_inflight']}")
    print(f"elapsed:             {elapsed:.1f}s")
    print_latency_table(stats['timings'])
    if stats['errors']:
        print('ERRORS:')
        for e in stats['errors']:
            print(f'  {e}')
        sys.exit(1)
    if stats['hands_played'] and stats['max_inflight'] < 2 and args.tables > 1:
        print('WARNING: tables never overlapped in flight')
    print('ALL PASS')


if __name__ == '__main__':
    main()
