"""Wrapper for loading a trained DeepStack value network and running inference.

Usage:
    nn = ValueNn(street)   # loads the model for the given street
    nn.get_value(inputs, output)  # fills output tensor with NN predictions
"""

import os
import torch
import torch.nn as nn

from deepstack import settings
from deepstack.nets import net_builder


class ValueNn:
    """Loads a trained value network and provides a simple inference API."""

    def __init__(self, street: int, bucket_count: int = None,
                 compile_net: bool = True):
        """
        Args:
            street: which street this network evaluates
                    (settings.FLOP, settings.TURN, settings.PREFLOP for aux).
            bucket_count: override default bucket count
                          (e.g. 169 for auxiliary preflop network).
            compile_net: apply torch.compile for faster inference (CUDA/CPU).
        """
        self.street = street
        self.bucket_count = bucket_count or settings.bucket_count

        model_path = self._get_model_path(street)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"No trained model found for street {street} at {model_path}. "
                f"Train the model first using scripts/train.py.")

        checkpoint = torch.load(model_path, map_location=settings.device,
                                weights_only=True)
        self._check_bucket_scheme(checkpoint, model_path, street)
        if 'ensemble_state_dicts' in checkpoint:
            # Output-averaged ensemble packaged as one file; every consumer
            # keeps calling get_value and sees the member mean.
            self.net: nn.Module = net_builder.build_ensemble_net(
                self.bucket_count, checkpoint['ensemble_state_dicts'])
        else:
            self.net = net_builder.build_net(self.bucket_count)
            self.net.load_state_dict(checkpoint['model_state_dict'])
        self.net.to(settings.device)
        self.net.eval()

        if compile_net and self._can_compile():
            try:
                self.net = torch.compile(self.net)
            except Exception as e:
                print(f"torch.compile unavailable, using eager mode: {e}")

        info = {k: v for k, v in checkpoint.items()
                if k not in ('model_state_dict', 'ensemble_state_dicts')}
        if 'ensemble_state_dicts' in checkpoint:
            info['ensemble_members'] = len(checkpoint['ensemble_state_dicts'])
        print(f"Loaded value network for street {street}: {info}")

    def _check_bucket_scheme(self, checkpoint: dict, model_path: str,
                             street: int):
        """Refuse a checkpoint whose bucket indices mean different hands.

        Data bucketized under one scheme and inference run under another
        produces well-formed, completely meaningless output with no error
        anywhere (CLAUDE.md), so this is the one place the mismatch can be
        caught. Checkpoints older than the stamp are assumed 'global' —
        everything trained before the field existed was. Preflop (aux) uses
        169 fixed hand types and is scheme-independent.
        """
        if street == settings.PREFLOP:
            return
        trained_scheme = checkpoint.get('bucket_scheme', 'global')
        active_scheme = settings.bucket_scheme
        if trained_scheme != active_scheme:
            raise RuntimeError(
                f'{model_path} was trained under bucket scheme '
                f'{trained_scheme!r} but settings.bucket_scheme is '
                f'{active_scheme!r}. The bucket indices mean different hand '
                f'sets, so every prediction would be silent garbage. Set '
                f'DEEPSTACK_BUCKET_SCHEME={trained_scheme} or load a '
                f'checkpoint trained under {active_scheme!r}.')
        trained_count = checkpoint.get('bucket_count')
        if trained_count is not None and trained_count != self.bucket_count:
            raise RuntimeError(
                f'{model_path} was trained with bucket_count='
                f'{trained_count} but inference is configured for '
                f'{self.bucket_count}. Set DEEPSTACK_BUCKET_COUNT to match.')

    @staticmethod
    def _can_compile() -> bool:
        if str(settings.device) == 'mps':
            return False
        if not hasattr(torch, 'compile'):
            return False
        return True

    @staticmethod
    def _get_model_path(street: int) -> str:
        street_names = {
            settings.PREFLOP: 'preflop',
            settings.FLOP: 'flop',
            settings.TURN: 'turn',
            settings.RIVER: 'river',
        }
        name = street_names.get(street, f'street_{street}')
        return os.path.join(settings.model_directory, f'{name}_value_net.pt')

    @torch.no_grad()
    def get_value(self, inputs: torch.Tensor, output: torch.Tensor):
        """Run the network on a batch of inputs.

        Args:
            inputs: (batch, 2 * bucket_count + 1) — [P1_range, P2_range, pot]
            output: (batch, 2 * bucket_count) — filled in-place with CFVs.
        """
        output.copy_(self.net(inputs))

