"""Client for bot_server.py's public `/v1/decision` protocol.

Deliberately an ordinary HTTP client with no privileged access: the UI asks the
bot exactly what any other client would ask, so whatever we see here is what a
real opponent would see. The full request and response are kept alongside each
answer for the debug panel — that pair is enough to replay a decision by hand.
"""

import httpx

from deepstack.cards import card_tools
from deepstack.settings import Players

_PLAYER_POSITION = {Players.P1: 'sb', Players.P2: 'bb'}


class BotError(Exception):
    """The bot could not answer. ``code`` distinguishes why."""

    def __init__(self, code: str, message: str, status: int = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    @property
    def fatal_for_hand(self) -> bool:
        """True when retrying cannot help — the hand has to be abandoned."""
        return self.code in ('history_desync', 'session_lost', 'hand_finished',
                             'not_our_turn', 'hole_cards_changed')


def build_request(table_id: str, hand) -> dict:
    """The exact JSON body asking ``hand``'s bot seat for a decision."""
    return {
        'table_id': table_id,
        'hand_id': hand.hand_id,
        'position': hand.bot_position,
        'hole_cards': hand.bot_hole_strings,
        'board': [card_tools.card_to_string(c) for c in hand.board],
        'actions': [
            {'actor': _PLAYER_POSITION[item['actor']],
             'action': item['action'],
             **({'amount': item['amount']} if 'amount' in item else {})}
            for item in hand.actions
        ],
    }


class BotClient:
    def __init__(self, base_url: str, auth_token: str = None,
                 timeout: float = 600.0, transport=None):
        self.base_url = base_url.rstrip('/')
        headers = {'Authorization': f'Bearer {auth_token}'} if auth_token else {}
        self._client = httpx.Client(base_url=self.base_url, headers=headers,
                                    timeout=timeout, transport=transport)

    def close(self):
        self._client.close()

    def health(self) -> dict:
        return self._get('/v1/health')

    def decide_raw(self, payload: dict) -> dict:
        """Ask for a decision from a hand-crafted body (warmup, replays)."""
        return self._post('/v1/decision', payload)

    def drop_table(self, table_id: str):
        """Best-effort session cleanup; a leftover table is harmless."""
        try:
            self._client.delete(f'/v1/tables/{table_id}')
        except httpx.RequestError:
            pass

    def decide(self, table_id: str, hand) -> dict:
        """Ask for the bot's action. Returns the answer plus the raw exchange."""
        payload = build_request(table_id, hand)
        response = self._post('/v1/decision', payload)
        if response.get('action') not in ('fold', 'call', 'raise'):
            raise BotError('bad_response',
                           f'Bot returned action {response.get("action")!r}')
        return {
            'action': response['action'],
            'amount': response.get('amount'),
            'request': payload,
            'response': response,
        }

    # -- transport ----------------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        try:
            reply = self._client.post(path, json=payload)
        except httpx.RequestError as exc:
            raise BotError('unreachable',
                           f'Bot service at {self.base_url} is unreachable: '
                           f'{exc}') from exc
        return self._unwrap(reply)

    def _get(self, path: str) -> dict:
        try:
            reply = self._client.get(path)
        except httpx.RequestError as exc:
            raise BotError('unreachable',
                           f'Bot service at {self.base_url} is unreachable: '
                           f'{exc}') from exc
        return self._unwrap(reply)

    @staticmethod
    def _unwrap(reply: httpx.Response) -> dict:
        if reply.status_code // 100 == 2:
            return reply.json()
        code, message = 'http_error', reply.text
        try:
            error = reply.json().get('error') or {}
            code = error.get('code', code)
            message = error.get('message', message)
        except ValueError:
            pass
        raise BotError(code, message, status=reply.status_code)
