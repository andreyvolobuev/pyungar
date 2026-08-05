"""FastAPI application: HTTP protocol v1 over the TableManager.

Endpoints are sync `def` — FastAPI runs them in a threadpool, which is
exactly the model for blocking solves; the TableManager's per-table locks and
the global solve semaphore bound the actual concurrency.
"""

import time
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from deepstack import settings
from deepstack.services.bot.config import ServerConfig
from deepstack.services.bot.hand_replay import ReplayError
from deepstack.services.bot.schemas import DecisionRequest
from deepstack.services.bot.table_manager import ServiceError, TableManager

_ERROR_STATUS = {'history_desync': 409, 'session_lost': 409}


def _error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={'error': {'code': code, 'message': message}})


def build_engine_factory(config: ServerConfig):
    if config.engine == 'random':
        from deepstack.services.bot.engines import RandomEngine
        counter = {'n': 0}

        def factory():
            counter['n'] += 1
            seed = (None if config.random_seed is None
                    else config.random_seed + counter['n'])
            return RandomEngine(seed=seed)
        return factory, {'mode': config.engine, 'models': {}, 'device': str(settings.device)}

    if config.engine == 'deepstack':
        from deepstack.services.bot.engines import DeepStackEngine
        from deepstack.services.bot.models import ModelProvider
        provider = ModelProvider(mode=config.models,
                                 compile_net=config.compile_net)
        return (lambda: DeepStackEngine(provider)), provider.describe()

    raise ValueError(f"Unknown engine {config.engine!r} "
                     f"(expected 'random' or 'deepstack')")


def create_app(config: ServerConfig) -> FastAPI:
    if config.cfr_iters:
        settings.apply_cfr_iter_overrides(config.cfr_iters)

    engine_factory, models_info = build_engine_factory(config)
    manager = TableManager(engine_factory=engine_factory,
                           max_parallel_solves=config.max_parallel_solves,
                           idle_ttl_s=config.idle_ttl_s)
    started_at = time.monotonic()

    async def check_auth(request: Request):
        if config.auth_token is None:
            return
        header = request.headers.get('Authorization', '')
        if header != f'Bearer {config.auth_token}':
            raise _Unauthorized()

    app = FastAPI(title='DeepStack NLHE bot service', version='1',
                  dependencies=[Depends(check_auth)])
    app.state.manager = manager

    @app.exception_handler(_Unauthorized)
    async def unauthorized_handler(request, exc):
        return _error_response(401, 'unauthorized', 'Missing or invalid bearer token')

    @app.exception_handler(ReplayError)
    async def replay_error_handler(request, exc: ReplayError):
        return _error_response(400, exc.code, str(exc))

    @app.exception_handler(ServiceError)
    async def service_error_handler(request, exc: ServiceError):
        return _error_response(_ERROR_STATUS.get(exc.code, 400), exc.code, str(exc))

    @app.post('/v1/decision')
    def decision(req: DecisionRequest):
        response = manager.handle_decision(req)
        return response.model_dump(exclude_none=True)

    @app.get('/v1/health')
    def health():
        return {
            'status': 'ok',
            'engine': config.engine,
            'models': models_info.get('models', {}),
            'models_mode': models_info.get('mode'),
            'device': str(settings.device),
            'tables_active': len(manager.list_tables()),
            'max_parallel_solves': config.max_parallel_solves,
            'uptime_s': round(time.monotonic() - started_at, 3),
        }

    @app.get('/v1/tables')
    def tables():
        return {'tables': manager.list_tables()}

    @app.delete('/v1/tables/{table_id}')
    def delete_table(table_id: str):
        if manager.delete_table(table_id):
            return Response(status_code=204)
        return _error_response(404, 'unknown_table', f'No table {table_id!r}')

    return app


class _Unauthorized(Exception):
    pass
