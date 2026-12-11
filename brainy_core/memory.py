"""In-memory rolling conversation memory (char-budget, whole-message).

Holds the recent user/assistant turns per chat so the next request can include
short multi-turn context. It is intentionally in-memory only: the content of
private conversations is never written to disk (see AGENTS.md). Only the
per-chat budget *setting* is persisted by ``storage``.

The budget is counted in characters because the routed model changes from
request to request and every provider tokenizes differently. One character is
worth at least three tokens on the models this bot is routed to (measured:
3.10 chars/token on Cyrillic through the free combo), so ``estimate_tokens``
divides by three - the conservative side.
"""

from __future__ import annotations

import math

from brainy_core.inference import ChatMessage

# Selectable budgets in characters: no memory / a few turns / a long thread /
# as much as one request can carry. 150k characters is the ceiling; the send
# budget below trims any history that would not fit next to the question.
MEMORY_BUDGET_OPTIONS: tuple[int, ...] = (0, 10_000, 50_000, 150_000)

# What a new chat gets. ~50k characters is about 16k tokens: more than ChatGPT
# Free gives per conversation and small enough for the smallest window the
# combo routes to.
DEFAULT_MEMORY_BUDGET = 50_000

# Values older releases stored that the ladder no longer offers. They stay valid
# settings, so they are mapped forward instead of being rejected: a chat that
# picked "~1000 characters" gets the nearest option above it. 10_000 is still on
# the ladder, so it is left alone - nobody's memory shrinks or jumps silently.
LEGACY_BUDGETS: dict[int, int] = {1_000: 10_000}

# Hard ceiling for everything that goes into one request: history + question +
# document text. 150k characters is ~48k tokens at the measured worst ratio,
# under the 65k window configured for the gateway and far under every combo
# member's real window (131k-1M). The reply cap comes on top of this.
MAX_SENT_CHARS = 150_000

# The stored buffer must be able to hold MORE than one request, otherwise it
# silently forgets turns the character budget still has room for: with a cap of
# 200 messages a chat at the top budget lost its first turn and the model could
# not answer a question about it (measured). Two requests' worth of characters
# plus a message count as a second guard for very short messages.
MAX_STORED_CHARS = 2 * MAX_SENT_CHARS
MAX_STORED_MESSAGES = 2_000

# Map a budget value to its translation key for UI labels.
BUDGET_LABEL_KEY: dict[int, str] = {
    0: "memory_off",
    10_000: "memory_small",
    50_000: "memory_medium",
    150_000: "memory_large",
}

_user_history: dict[int, list[ChatMessage]] = {}


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for ``text`` (never under-counts non-Latin text)."""

    return math.ceil(len(text) / 3) if text else 0


def normalize_budget(value: int) -> int:
    """Map a stored value to a selectable budget, or 0 for an unknown one."""

    if value in MEMORY_BUDGET_OPTIONS:
        return value
    return LEGACY_BUDGETS.get(value, 0)


def is_valid_budget(budget: int) -> bool:
    """Return True for a known memory-budget value, including legacy ones."""

    return budget in MEMORY_BUDGET_OPTIONS or budget in LEGACY_BUDGETS


def add_turn(chat_id: int, user_message: ChatMessage, assistant_message: ChatMessage) -> None:
    """Append one completed (user, assistant) turn to the rolling buffer."""

    history = _user_history.setdefault(chat_id, [])
    history.append(user_message)
    history.append(assistant_message)
    total = sum(len(message.content) for message in history)
    while history and (total > MAX_STORED_CHARS or len(history) > MAX_STORED_MESSAGES):
        total -= len(history.pop(0).content)


def get_history(chat_id: int, budget: int, *, reserve_chars: int = 0) -> tuple[ChatMessage, ...]:
    """Return prior turns bounded to ``budget`` characters, whole messages only.

    Messages are taken from the most recent end and never split. A non-positive
    budget returns no history (the 0-turn baseline). ``reserve_chars`` is the
    room the current question and any attachment text need, so the whole
    request stays inside ``MAX_SENT_CHARS``.
    """

    if budget <= 0:
        return ()
    budget = min(budget, MAX_SENT_CHARS - reserve_chars)
    if budget <= 0:
        return ()
    history = _user_history.get(chat_id)
    if not history:
        return ()

    selected: list[ChatMessage] = []
    total = 0
    for message in reversed(history):
        size = len(message.content)
        if selected and total + size > budget:
            break
        selected.append(message)
        total += size
    selected.reverse()
    return tuple(selected)


def clear(chat_id: int) -> None:
    """Drop any stored history for a chat (e.g. on memory budget set to 0)."""

    _user_history.pop(chat_id, None)


def _reset_for_testing() -> None:
    """Clear all in-memory history. Test helper only."""

    _user_history.clear()


__all__ = [
    "BUDGET_LABEL_KEY",
    "DEFAULT_MEMORY_BUDGET",
    "LEGACY_BUDGETS",
    "MAX_SENT_CHARS",
    "MEMORY_BUDGET_OPTIONS",
    "add_turn",
    "clear",
    "estimate_tokens",
    "get_history",
    "is_valid_budget",
    "normalize_budget",
]
