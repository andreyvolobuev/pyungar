"""Model loading for the service: load once, share across all tables.

ModelProvider owns the three value networks (flop/turn/preflop-aux) and the
expensive preflop first-node solve, paid once at startup. Every table gets a
ContinualResolving wired to the same networks, the same first-node solve and
the same preflop cache. mode='mock' substitutes deterministic random-weight
networks with the exact ValueNn interface, so the full solver path runs before
any real checkpoint exists.
"""

import hashlib
import os

import torch

from deepstack import settings
from deepstack.solver.continual_resolving import ContinualResolving, _ResolvingCache
from deepstack.services.bot import first_node_cache

_REAL_CHECKPOINTS = {
    'flop': 'flop_value_net.pt',
    'turn': 'turn_value_net.pt',
    'preflop_aux': 'preflop_value_net.pt',
}


class MockValueNn:
    """Drop-in for ValueNn: deterministic seeded linear projection.

    Outputs are poker-nonsense but exercise the exact inference interface
    (get_value(inputs, output) with (B, 2*BC+1) -> (B, 2*BC)).
    """

    def __init__(self, street: int, bucket_count: int = None):
        self.street = street
        self.bucket_count = bucket_count or settings.bucket_count
        bc = self.bucket_count
        gen = torch.Generator().manual_seed(0xB07 + street * 31 + bc)
        weights = torch.randn(2 * bc + 1, 2 * bc, generator=gen) * 0.01
        self._weights = weights.to(device=settings.device, dtype=settings.dtype)

    @torch.no_grad()
    def get_value(self, inputs: torch.Tensor, output: torch.Tensor):
        output.copy_(inputs @ self._weights)


class ModelProvider:
    """Loads models once and builds per-table resolvers that share them."""

    def __init__(self, mode: str = 'real', compile_net: bool = True):
        if mode not in ('real', 'mock'):
            raise ValueError(f"mode must be 'real' or 'mock', got {mode!r}")
        self.mode = mode

        if mode == 'mock':
            self.nn_flop = MockValueNn(settings.FLOP)
            self.nn_turn = MockValueNn(settings.TURN)
            self.nn_aux = MockValueNn(settings.PREFLOP, settings.aux_bucket_count)
        else:
            self._check_checkpoints_present()
            from deepstack.nets.value_nn import ValueNn
            self.nn_turn = ValueNn(settings.TURN, compile_net=compile_net)
            self.nn_flop = ValueNn(settings.FLOP, compile_net=compile_net)
            self.nn_aux = ValueNn(settings.PREFLOP,
                                  bucket_count=settings.aux_bucket_count,
                                  compile_net=compile_net)

        # The preflop first-node solve is a pure function of (weights, CFR
        # config, game constants): load it from disk when cached, otherwise
        # solve once and persist. All tables share the result either way.
        cache_key = first_node_cache.first_node_cache_key(self._models_fingerprint())
        cached = first_node_cache.load_first_node(cache_key)
        if cached is not None:
            self.shared_first_node = cached
            self._preflop_cache = _ResolvingCache(settings.preflop_cache_max_size)
        else:
            template = ContinualResolving(nn_value_flop=self.nn_flop,
                                          nn_value_turn=self.nn_turn,
                                          nn_value_aux=self.nn_aux)
            self.shared_first_node = (template.first_node_resolving,
                                      template.starting_cfvs_p1)
            self._preflop_cache = template._preflop_cache
            first_node_cache.save_first_node(cache_key,
                                             template.first_node_resolving,
                                             template.starting_cfvs_p1)

    def _models_fingerprint(self) -> str:
        """Identity of the loaded weights, for first-node cache invalidation."""
        if self.mode == 'mock':
            return 'mock-v1'
        h = hashlib.sha256()
        for fname in sorted(_REAL_CHECKPOINTS.values()):
            with open(os.path.join(settings.model_directory, fname), 'rb') as f:
                h.update(f.read())
        return h.hexdigest()

    @staticmethod
    def _check_checkpoints_present():
        missing = [os.path.join(settings.model_directory, fname)
                   for fname in _REAL_CHECKPOINTS.values()
                   if not os.path.exists(os.path.join(settings.model_directory, fname))]
        if missing:
            raise FileNotFoundError(
                'Missing model checkpoints (drop trained models here or use '
                f'--models mock): {", ".join(missing)}')

    def new_resolver(self) -> ContinualResolving:
        return ContinualResolving(nn_value_flop=self.nn_flop,
                                  nn_value_turn=self.nn_turn,
                                  nn_value_aux=self.nn_aux,
                                  shared_first_node=self.shared_first_node,
                                  preflop_cache=self._preflop_cache)

    def describe(self) -> dict:
        return {
            'mode': self.mode,
            'models': {name: type(nn).__name__ for name, nn in
                       [('flop', self.nn_flop), ('turn', self.nn_turn),
                        ('preflop_aux', self.nn_aux)]},
            'device': str(settings.device),
        }
