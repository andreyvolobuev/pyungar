import torch

from deepstack import settings


class BetSizing:
    """Computes the allowed bet sizes at a game state.

    Returns only raise / bet actions. Fold and check/call are handled by the
    tree builder. The implementation respects no-limit minimum-raise rules and
    the "betting not reopened by a short all-in" rule via state carried on the
    public tree node.
    """

    def __init__(self, pot_fractions: list[float] | None = None):
        self.pot_fractions = pot_fractions or settings.bet_sizing_default

    def get_possible_bets(self, node) -> torch.Tensor:
        cp = int(node.current_player)
        assert cp in (1, 2), f'Invalid current_player: {cp}'
        opp = 3 - cp
        cp_idx = cp - 1
        opp_idx = opp - 1

        opp_bet = float(node.bets[opp_idx])
        cp_bet = float(node.bets[cp_idx])
        assert cp_bet <= opp_bet + 1e-9, 'Acting player has bet more than opponent'

        # If the player already acted since the last full raise and is now only
        # facing a short all-in, raising is not legal because betting was not
        # reopened.
        acted = getattr(node, 'acted_since_last_full_raise', [False, False])
        if cp_bet < opp_bet and acted[cp_idx]:
            return torch.zeros(0, 2, dtype=settings.dtype, device=settings.device)

        max_raise_size = settings.stack - opp_bet
        if max_raise_size <= 0:
            return torch.zeros(0, 2, dtype=settings.dtype, device=settings.device)

        last_full_raise_size = float(getattr(node, 'last_full_raise_size', settings.big_blind))
        min_raise_size = max(last_full_raise_size, settings.big_blind)
        min_raise_size = min(min_raise_size, max_raise_size)

        if min_raise_size == max_raise_size:
            out = torch.full((1, 2), float(opp_bet), dtype=settings.dtype,
                             device=settings.device)
            out[0, cp_idx] = opp_bet + max_raise_size
            return out

        pot_after_call = opp_bet * 2.0

        bets = []
        seen = set()
        for frac in self.pot_fractions:
            raise_size = pot_after_call * float(frac)
            if raise_size < min_raise_size or raise_size >= max_raise_size:
                continue
            pair = [float(opp_bet), float(opp_bet)]
            pair[cp_idx] = opp_bet + raise_size
            key = tuple(int(round(x)) for x in pair)
            if key not in seen:
                seen.add(key)
                bets.append(pair)

        allin_pair = [float(opp_bet), float(opp_bet)]
        allin_pair[cp_idx] = opp_bet + max_raise_size
        key = tuple(int(round(x)) for x in allin_pair)
        if key not in seen:
            bets.append(allin_pair)

        return torch.tensor(bets, dtype=settings.dtype, device=settings.device)
