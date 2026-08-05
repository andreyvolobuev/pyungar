"""Service dependencies are installed and importable (M0)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DEEPSTACK_DEVICE', 'cpu')


def test_fastapi_importable():
    import fastapi  # noqa: F401


def test_uvicorn_importable():
    import uvicorn  # noqa: F401


def test_pydantic_v2():
    import pydantic
    assert int(pydantic.VERSION.split('.')[0]) >= 2


def test_httpx_importable():
    import httpx  # noqa: F401


def test_bot_service_package():
    import deepstack.services.bot as bot_service  # noqa: F401


if __name__ == '__main__':
    test_fastapi_importable()
    test_uvicorn_importable()
    test_pydantic_v2()
    test_httpx_importable()
    test_bot_service_package()
    print('OK')
