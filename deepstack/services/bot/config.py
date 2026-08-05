"""Server configuration. All money units are bot chips (SB=50/BB=100)."""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ServerConfig:
    host: str = '127.0.0.1'
    port: int = 8777
    engine: str = 'deepstack'         # 'deepstack' | 'random' (dev/testing)
    models: str = 'real'              # 'real' | 'mock' (dev/testing)
    max_parallel_solves: int = 1
    auth_token: Optional[str] = field(
        default_factory=lambda: os.environ.get('BOT_AUTH_TOKEN') or None)
    idle_ttl_s: float = 3600.0
    cfr_iters: Optional[str] = None   # forwarded to settings.apply_cfr_iter_overrides
    compile_net: bool = True
    random_seed: Optional[int] = None
