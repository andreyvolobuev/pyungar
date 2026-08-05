"""HTTP protocol models (v1) and conversion to internal solver types.

All money amounts are bot chips: SB=50, BB=100, stack=20000. Raise amounts are
cumulative raise-TO totals for the whole hand. Positions: 'sb' = dealer =
Players.P1 (acts first preflop), 'bb' = Players.P2.
"""

import hashlib
import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from deepstack.cards import card_tools
from deepstack.settings import Players

_POSITION_TO_PLAYER = {'sb': Players.P1, 'bb': Players.P2}
_VALID_CARDS = {card_tools.card_to_string(c) for c in range(card_tools.CARD_COUNT)}


def _to_card(s: str) -> int:
    if s not in _VALID_CARDS:
        raise ValueError(f'invalid card {s!r} (expected e.g. "As", "7h")')
    return card_tools.string_to_card(s)


class ActionItem(BaseModel):
    model_config = ConfigDict(extra='forbid')

    actor: Literal['sb', 'bb']
    action: Literal['fold', 'call', 'check', 'raise']
    amount: Optional[int] = None

    @model_validator(mode='after')
    def _amount_iff_raise(self):
        if self.action == 'raise' and self.amount is None:
            raise ValueError('raise requires an amount (cumulative raise-to)')
        if self.action != 'raise' and self.amount is not None:
            raise ValueError(f'amount is only allowed on raise, not {self.action}')
        return self

    def to_internal(self) -> dict:
        item = {'actor': _POSITION_TO_PLAYER[self.actor], 'action': self.action}
        if self.action == 'raise':
            item['amount'] = self.amount
        return item


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    table_id: str = Field(min_length=1, max_length=64)
    hand_id: str = Field(min_length=1, max_length=64)
    position: Literal['sb', 'bb']
    hole_cards: list[str] = Field(min_length=2, max_length=2)
    board: list[str] = Field(default_factory=list, max_length=5)
    actions: list[ActionItem] = Field(default_factory=list)

    @field_validator('hole_cards', 'board')
    @classmethod
    def _valid_cards(cls, cards):
        for c in cards:
            _to_card(c)
        return cards

    @model_validator(mode='after')
    def _no_duplicate_cards(self):
        seen = set()
        for c in self.hole_cards + self.board:
            if c in seen:
                raise ValueError(f'duplicate card {c!r}')
            seen.add(c)
        return self

    @property
    def position_internal(self) -> int:
        return _POSITION_TO_PLAYER[self.position]

    @property
    def hole_cards_internal(self) -> list[int]:
        return [_to_card(c) for c in self.hole_cards]

    @property
    def board_internal(self) -> list[int]:
        return [_to_card(c) for c in self.board]

    @property
    def actions_internal(self) -> list[dict]:
        return [item.to_internal() for item in self.actions]


class DecisionResponse(BaseModel):
    table_id: str
    hand_id: str
    action: Literal['fold', 'call', 'raise']
    amount: Optional[int] = None
    engine: str
    compute_ms: float
    queue_ms: float = 0.0
    decision_index: int


class ErrorBody(BaseModel):
    code: str
    message: str


def request_fingerprint(req: DecisionRequest) -> str:
    """Stable digest of the decision-relevant request content."""
    payload = req.model_dump(exclude_none=True)
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(blob.encode()).hexdigest()
