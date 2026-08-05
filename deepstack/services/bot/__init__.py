"""Multi-table poker bot HTTP service.

Long-running service: models load once, N concurrent tables, decisions over
HTTP+JSON (see bot_service/schemas.py for the protocol). Run via bot_server.py
from the deepstack_nlhe/ working directory.
"""
