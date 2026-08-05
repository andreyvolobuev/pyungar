import torch
from typing import Optional

from deepstack import settings
from deepstack.cards import card_tools

HC = card_tools.HAND_COUNT

_REGRET_EPSILON = 1e-8


class CFRDGadget:
    """CFR-D gadget for generating opponent ranges during re-solving.

    Per Algorithm S1 (RANGEGADGET) in the DeepStack supplement: the opponent
    chooses per hand whether to Follow through into the subgame or Terminate
    and receive the guaranteed counterfactual value from the previous solve.
    Regret matching+ over this two-action game produces follow-through
    probabilities that serve directly as the opponent's reach probabilities
    (range) at the re-solve root.
    """

    def __init__(self, board: Optional[torch.Tensor],
                 player_range: torch.Tensor,
                 opponent_cfvs: torch.Tensor):
        self.terminate_values = opponent_cfvs.clone()
        self.range_mask = card_tools.get_possible_hand_indexes(board)

        self.play_regrets = torch.zeros(HC, dtype=settings.dtype, device=settings.device)
        self.terminate_regrets = torch.zeros(HC, dtype=settings.dtype, device=settings.device)

        self.play_strategy = torch.zeros(HC, dtype=settings.dtype, device=settings.device)
        self.terminate_strategy = self.range_mask.clone()

    def set_warm_start_range(self, warm_range: torch.Tensor):
        """Initialize play/terminate strategies from a warm-start range.

        The warm range represents estimated per-hand follow-through
        probabilities.  We set play_strategy = warm_range (masked) and
        terminate_strategy = 1 - play_strategy, then seed the regrets so
        the first regret-matching iteration starts near this estimate.
        """
        self.play_strategy = (warm_range * self.range_mask).clamp(min=0, max=1)
        self.terminate_strategy = (1.0 - self.play_strategy) * self.range_mask

        self.play_regrets = self.play_strategy.clone().clamp(min=_REGRET_EPSILON)
        self.terminate_regrets = self.terminate_strategy.clone().clamp(min=_REGRET_EPSILON)

    def compute_opponent_range(self, current_opponent_cfvs: torch.Tensor,
                               iteration: int) -> torch.Tensor:
        """Run one gadget iteration and return the opponent range.

        Returns the raw follow-through probability per hand (NOT normalized
        to sum to 1).  In CFR the range vector represents reach probabilities
        whose absolute magnitude matters for correct CFV computation.
        """
        play_values = current_opponent_cfvs
        terminate_values = self.terminate_values

        total_values = (
            play_values * self.play_strategy
            + terminate_values * self.terminate_strategy
        )

        self.play_regrets.add_(play_values - total_values)
        self.terminate_regrets.add_(terminate_values - total_values)

        self.play_regrets.clamp_(min=_REGRET_EPSILON)
        self.terminate_regrets.clamp_(min=_REGRET_EPSILON)

        regret_sum = self.play_regrets + self.terminate_regrets
        self.play_strategy = self.play_regrets / regret_sum
        self.terminate_strategy = self.terminate_regrets / regret_sum

        self.play_strategy.mul_(self.range_mask)
        self.terminate_strategy.mul_(self.range_mask)

        return self.play_strategy.clone()

