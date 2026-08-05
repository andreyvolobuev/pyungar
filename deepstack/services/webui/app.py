"""FastAPI wiring: static files plus a thin JSON layer over TableSession.

Endpoints are sync `def` so FastAPI runs them on the threadpool; none of them
block on a solve — the bot thinks on its own thread and the browser polls
`/api/state`.
"""

import os
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from deepstack.services.webui.bot_client import BotClient
from deepstack.services.webui.session import SessionError, TableSession
from deepstack.services.webui.warmup import Warmup

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')


class ActionBody(BaseModel):
    model_config = ConfigDict(extra='forbid')

    action: str = Field(pattern='^(fold|check|call|raise)$')
    # Optional[...], not `int = None`: the browser sends an explicit null for
    # everything that is not a raise, and a bare `int` rejects it with a 422.
    amount: Optional[int] = None
    seq: Optional[int] = None


def create_app(bot_url: str, auth_token: str = None, timeout: float = 600.0,
               bot_client=None, warm: bool = True) -> FastAPI:
    client = bot_client or BotClient(bot_url, auth_token=auth_token,
                                     timeout=timeout)
    session = TableSession(client)
    warmup = Warmup(client)

    app = FastAPI(title='DeepStack NLHE web UI', version='1')
    app.state.session = session
    app.state.bot_url = bot_url
    app.state.warmup = warmup

    if warm:
        @app.on_event('startup')
        def start_warmup():
            warmup.start()

    @app.middleware('http')
    async def no_store(request, call_next):
        """Polled state must never be served from the browser cache.

        /api/state has no cache headers of its own, so a browser is free to
        reuse a heuristically cached copy — which freezes the table on a stale
        snapshot while the game moves on underneath it.
        """
        response = await call_next(request)
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store, must-revalidate'
        return response

    @app.exception_handler(SessionError)
    async def session_error_handler(request, exc: SessionError):
        return JSONResponse(status_code=exc.status,
                            content={'error': {'code': exc.code,
                                               'message': exc.message}})

    @app.get('/')
    def index():
        return FileResponse(os.path.join(STATIC_DIR, 'index.html'))

    @app.get('/api/state')
    def state():
        return session.snapshot()

    @app.post('/api/match/new')
    def new_match():
        session.new_match()
        return session.snapshot()

    @app.post('/api/hand/next')
    def next_hand():
        session.next_hand()
        return session.snapshot()

    @app.post('/api/action')
    def act(body: ActionBody):
        session.act(body.action, body.amount, body.seq)
        return session.snapshot()

    @app.post('/api/retry')
    def retry():
        session.retry()
        return session.snapshot()

    @app.get('/api/peek')
    def peek():
        return session.peek()

    @app.get('/api/bot/health')
    def bot_health():
        from deepstack.services.webui.bot_client import BotError
        try:
            return {'reachable': True, 'health': client.health(),
                    'warmup': warmup.status()}
        except BotError as exc:
            return {'reachable': False, 'code': exc.code, 'message': exc.message,
                    'warmup': warmup.status()}

    app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
    return app
