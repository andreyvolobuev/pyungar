"""Neural network architecture for DeepStack value estimation.

Input:  (batch, 2 * bucket_count + 1) — [P1_range, P2_range, pot_size]
Output: (batch, 2 * bucket_count)     — [P1_cfvs, P2_cfvs]

Architecture: 7 hidden layers × 500 units, PReLU activations.
Zero-sum layer: subtracts 0.5 * dot(raw_output, ranges) from output
to enforce EV_P1 + EV_P2 = 0.
"""

import torch
import torch.nn as nn

from deepstack import settings

BUCKET_COUNT = settings.bucket_count
PLAYER_COUNT = settings.player_count
OUTPUT_SIZE = BUCKET_COUNT * PLAYER_COUNT
INPUT_SIZE = OUTPUT_SIZE + 1


class ZeroSumLayer(nn.Module):
    """Adjusts network output so that expected values sum to zero.

    Given raw network output y and the ranges r = [r1, r2]:
      correction = 0.5 * sum(y * r)
      output = y - correction
    This guarantees dot(output, r) = 0, i.e. EV_P1 + EV_P2 = 0.
    """

    def forward(self, raw_output: torch.Tensor,
                ranges: torch.Tensor) -> torch.Tensor:
        dot = (raw_output * ranges).sum(dim=1, keepdim=True)
        return raw_output - 0.5 * dot


class DeepStackNet(nn.Module):
    """DeepStack value network with zero-sum output constraint."""

    def __init__(self,
                 bucket_count: int = BUCKET_COUNT,
                 hidden_layers: int = settings.nn_hidden_layers,
                 hidden_size: int = settings.nn_hidden_size,
                 extra_inputs: int = 0):
        super().__init__()

        self.bucket_count = bucket_count
        self.output_size = bucket_count * PLAYER_COUNT
        # extra_inputs: optional appended features (e.g. board one-hot).
        # They sit AFTER [ranges|pot], so the zero-sum range slice is unmoved.
        self.input_size = self.output_size + 1 + extra_inputs

        layers = []
        in_dim = self.input_size
        for i in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.PReLU())
            in_dim = hidden_size
        layers.append(nn.Linear(hidden_size, self.output_size))

        self.mlp = nn.Sequential(*layers)
        self.zero_sum = ZeroSumLayer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 2*bucket_count + 1)
               Layout: [P1_bucket_range, P2_bucket_range, pot_size]
        Returns:
            (batch, 2*bucket_count) — zero-sum adjusted CFVs.
        """
        raw = self.mlp(x)
        ranges = x[:, :self.output_size]
        return self.zero_sum(raw, ranges)


class MaskedHuberLoss(nn.Module):
    """Smooth L1 (Huber) loss that ignores impossible buckets via a mask."""

    def __init__(self):
        super().__init__()
        self.huber = nn.SmoothL1Loss(reduction='none')

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            outputs: (batch, 2*bucket_count) — network predictions.
            targets: (batch, 2*bucket_count) — ground truth CFVs.
            mask:    (batch, 2*bucket_count) — 1 for valid buckets, 0 otherwise.
        Returns:
            scalar loss.
        """
        masked_outputs = outputs * mask
        masked_targets = targets * mask

        elementwise = self.huber(masked_outputs, masked_targets)
        valid_count = mask.sum().clamp(min=1.0)
        return elementwise.sum() / valid_count


def build_net(bucket_count: int = BUCKET_COUNT) -> DeepStackNet:
    """Create a new DeepStack value network."""
    net = DeepStackNet(
        bucket_count=bucket_count,
        hidden_layers=settings.nn_hidden_layers,
        hidden_size=settings.nn_hidden_size,
    )
    return net.to(settings.device)


class EnsembleNet(nn.Module):
    """Output-average of independently trained value nets.

    Works only for members of comparable strength: averaging with a weaker
    member measurably DILUTES the best one (every mixed-strength ensemble
    tried lost to its best member), while four near-equal flop checkpoints
    cut the range-weighted card-space error 13% on both eval sets. Each
    member ends in its own ZeroSumLayer, and the zero-sum property survives
    the mean: dot(mean_i y_i, r) = mean_i dot(y_i, r) = 0.
    """

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.bucket_count = members[0].bucket_count

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.members[0](x)
        for member in self.members[1:]:
            out = out + member(x)
        return out / len(self.members)


def build_ensemble_net(bucket_count: int, state_dicts: list) -> EnsembleNet:
    """Assemble an EnsembleNet from a list of member state dicts."""
    if not state_dicts:
        raise ValueError('ensemble checkpoint holds no member state dicts')
    members = []
    for state in state_dicts:
        member = build_net(bucket_count=bucket_count)
        member.load_state_dict(state)
        members.append(member)
    return EnsembleNet(members).to(settings.device)

