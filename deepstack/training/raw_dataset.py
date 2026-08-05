"""Bucketize raw samples per mini-batch instead of once onto disk.

Pre-materializing the bucketized tensors costs 46.9 GiB for 2.1M turn samples
at 1000 buckets, 187.8 GiB at 4000 and 375.5 GiB at 8000 — which is the real
reason the bucket count has never been raised. Projecting inside the training
loop is cheap (one scatter_add per sample, with the per-board conversion
matrices cached) and makes the bucket count a flag.

Produces byte-comparable output to data_generation._bucketize_one_file; the
test asserts that equality, because any drift silently changes what the
network is trained on.
"""

import glob

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets.bucket_conversion import BucketConversion


class RawBucketDataset:
    """Lazy view over ``{prefix}_*.raw.pt`` that yields trainable batches."""

    def __init__(self, prefix: str, bucket_count: int, device: torch.device):
        self.bucket_count = int(bucket_count)
        self.device = device
        self._files = sorted(glob.glob(prefix + '_*.raw.pt'))
        if not self._files:
            raise FileNotFoundError(f'No raw samples at {prefix}_*.raw.pt')

        # (file index, row index) per global sample index. Only the counts are
        # read up front — sample payloads stay on disk until asked for.
        self._index = []
        for file_idx, path in enumerate(self._files):
            payload = torch.load(path, weights_only=True)
            self._index.extend(
                (file_idx, row) for row in range(int(payload['pot'].shape[0])))
        self._cached_file_idx = None
        self._cached_payload = None
        self._convs = {}

    def __len__(self) -> int:
        return len(self._index)

    def _payload(self, file_idx: int):
        if self._cached_file_idx != file_idx:
            self._cached_payload = torch.load(self._files[file_idx],
                                              weights_only=True)
            self._cached_file_idx = file_idx
        return self._cached_payload

    def _conv(self, board: torch.Tensor) -> BucketConversion:
        key = card_tools.board_to_key(board)
        conv = self._convs.get(key)
        if conv is None:
            conv = BucketConversion(bucket_count=self.bucket_count)
            conv.set_board(board)
            self._convs[key] = conv
        return conv

    def batch(self, indices: torch.Tensor):
        """-> (inputs, targets, mask) for the given global sample indices."""
        k = self.bucket_count
        n = int(indices.numel())
        inputs = torch.zeros(n, 2 * k + 1, dtype=settings.dtype,
                             device=self.device)
        targets = torch.zeros(n, 2 * k, dtype=settings.dtype,
                              device=self.device)
        mask = torch.zeros(n, 2 * k, dtype=settings.dtype, device=self.device)

        # Sorting keeps consecutive samples inside one file, so the payload
        # cache actually hits instead of thrashing on a shuffled epoch.
        order = sorted(range(n), key=lambda i: self._index[int(indices[i])])
        for out_row in order:
            file_idx, row = self._index[int(indices[out_row])]
            payload = self._payload(file_idx)

            board = payload['board'][row].to(torch.long)
            conv = self._conv(board)
            pot = max(float(payload['pot'][row]), 1.0)

            for player, (range_key, cfv_key) in enumerate(
                    (('p1_range', 'p1_cfv'), ('p2_range', 'p2_cfv'))):
                card_range = payload[range_key][row].to(
                    settings.device, settings.dtype)
                card_cfv = payload[cfv_key][row].to(
                    settings.device, settings.dtype)
                lo, hi = player * k, (player + 1) * k
                inputs[out_row, lo:hi] = conv.card_range_to_bucket_range(
                    card_range).to(self.device)
                targets[out_row, lo:hi] = conv.card_value_to_bucket_value(
                    card_cfv / pot, card_range).to(self.device)

            inputs[out_row, -1] = pot / settings.stack
            mask[out_row] = conv.get_possible_bucket_mask().repeat(
                settings.player_count).to(self.device)

        return inputs, targets, mask
