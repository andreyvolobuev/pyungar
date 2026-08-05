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
    """Lazy view over ``{prefix}_*.raw.pt`` that yields trainable batches.

    ``extra_prefixes`` folds further raw splits in as if they were part of
    ``prefix`` — used by the bootstrap path (``validate=False``) to fold a
    held-out valid split into training instead of holding it out, mirroring
    ``load_data(require_valid=False)``'s behaviour for the non-streaming
    path. A prefix that matches no files contributes nothing (no error),
    same as the non-streaming path treating an absent valid split as "just
    train on what's there".
    """

    def __init__(self, prefix: str, bucket_count: int, device: torch.device,
                 extra_prefixes: list[str] | None = None):
        self.bucket_count = int(bucket_count)
        self.device = device
        prefixes = [prefix] + list(extra_prefixes or [])
        self._files = sorted(
            f for p in prefixes for f in glob.glob(p + '_*.raw.pt'))
        if not self._files:
            patterns = ' or '.join(f'{p}_*.raw.pt' for p in prefixes)
            raise FileNotFoundError(f'No raw samples at {patterns}')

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
            # Matches _bucketize_one_file exactly: the clamp guards only the
            # CFV-normalization divisor (avoids /0 on a degenerate pot); the
            # input pot feature uses the raw, unclamped pot. Real pot samples
            # never go below 100 chips, so this is unreachable through real
            # data, but the two must stay the same quantity as the reference
            # or "byte-comparable" would quietly stop being true.
            pot_raw = float(payload['pot'][row])
            pot_clamped = max(pot_raw, 1.0)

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
                    card_cfv / pot_clamped, card_range).to(self.device)

            inputs[out_row, -1] = pot_raw / settings.stack
            mask[out_row] = conv.get_possible_bucket_mask().repeat(
                settings.player_count).to(self.device)

        return inputs, targets, mask
