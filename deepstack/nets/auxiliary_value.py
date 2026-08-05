"""Auxiliary value network for preflop evaluation using 169 hand types.

Paper (Supplement, "Auxiliary Network"):
  An auxiliary network takes inputs and provides outputs in a 169-bucket
  preflop representation (13×13 grid: pairs, suited, offsuit combos).
  This avoids the expensive enumeration of all C(52,3)=22100 possible flops
  that NextRoundValue would require at the preflop→flop boundary.

Provides the same interface as NextRoundValue.get_value_batch() so it
can be used as a drop-in nn_value in the lookahead.
"""

import torch

from deepstack import settings
from deepstack.cards import card_tools
from deepstack.buckets import bucketer

HC = card_tools.HAND_COUNT
PLAYERS = settings.player_count
AUX_BC = settings.aux_bucket_count  # 169


class AuxiliaryValue:
    """NN-based value estimator for preflop using 169 hand types."""

    def __init__(self, nn):
        """
        Args:
            nn: a ValueNn instance for the preflop auxiliary network
                (bucket_count=169).
        """
        self.nn = nn
        self.bucket_count = AUX_BC

        buckets = bucketer.compute_buckets(torch.tensor([], dtype=torch.long))
        self._bucket_idx = buckets.clamp(min=0).to(
            torch.long).to(settings.device)  # (HC,)
        self._valid_mask = (buckets >= 0).to(
            settings.dtype).to(settings.device)  # (HC,) — all 1.0 for preflop

    def get_value_batch(self, ranges_batch: torch.Tensor,
                        pot_sizes: torch.Tensor) -> torch.Tensor:
        """Batched CFV computation for multiple game states.

        Args:
            ranges_batch: (N, 2, HC) — ranges for N nodes.
            pot_sizes: (N,) — pot size for each node.
        Returns:
            (N, 2, HC) — counterfactual values for each node and player.
        """
        N = ranges_batch.shape[0]
        BC = self.bucket_count

        bucket_ranges = torch.zeros(
            PLAYERS, N, BC, dtype=settings.dtype, device=settings.device)

        for p in range(PLAYERS):
            masked = ranges_batch[:, p] * self._valid_mask.unsqueeze(0)
            idx = self._bucket_idx.unsqueeze(0).expand(N, -1)
            bucket_ranges[p].scatter_add_(1, idx, masked)

        range_sum = bucket_ranges.sum(dim=2)  # (2, N)
        value_norm = torch.zeros_like(range_sum)
        value_norm[0] = range_sum[1]
        value_norm[1] = range_sum[0]

        safe_sum = range_sum.unsqueeze(2).clamp(min=1e-9)
        normalized = bucket_ranges / safe_sum  # (2, N, BC)

        nn_input = torch.zeros(
            N, 2 * BC + 1, dtype=settings.dtype, device=settings.device)
        nn_input[:, :BC] = normalized[0]
        nn_input[:, BC:2*BC] = normalized[1]
        nn_input[:, -1] = pot_sizes / settings.stack

        nn_output = torch.zeros(
            N, 2 * BC, dtype=settings.dtype, device=settings.device)
        self.nn.get_value(nn_input, nn_output)

        nn_values = nn_output.view(N, PLAYERS, BC).permute(1, 0, 2)  # (2, N, BC)

        nn_values = nn_values * value_norm.unsqueeze(2)

        card_values = torch.zeros(
            N, PLAYERS, HC, dtype=settings.dtype, device=settings.device)
        idx = self._bucket_idx.unsqueeze(0).expand(N, -1)

        for p in range(PLAYERS):
            gathered = nn_values[p].gather(1, idx)  # (N, HC)
            gathered = gathered * self._valid_mask.unsqueeze(0)
            card_values[:, p] = gathered

        return card_values

