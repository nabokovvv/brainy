"""Access codes: the line between the free mode and full access.

Access is sold outside the bot (ggsell, funpay, avito ...). The owner creates
codes with ``tools/access_codes.py``; a user sends one to the bot in a private
chat, and that chat gets full access for the number of days the code carries.

What is stored: the SHA-256 of each code (never the code itself), which chat
redeemed it and when, and per chat the moment full access ends. No message
content. A code has 80 random bits, so the hash needs no salt and guessing is
hopeless even before the attempt limit.

Free mode is the same model with less around it: no web search, no pictures or
files, a short memory and short documents. It costs nothing to offer and keeps
the bot useful for someone deciding whether to buy.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

_T = TypeVar("_T")

CODE_PREFIX = "BRN"
# Crockford base32: no I, L, O or U, so a code read aloud or retyped survives.
_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CODE_LENGTH = 16
_SECONDS_PER_DAY = 86_400
MAX_CODE_DAYS = 3_660
MAX_CODES_PER_BATCH = 1_000

FREE_MEMORY_BUDGET = 10_000
FREE_DOCUMENT_CHARS = 8_000

_LOOKALIKES = str.maketrans({"O": "0", "I": "1", "L": "1"})
_SEPARATORS = re.compile(r"[\s\-_]+")
_PREFIXED = re.compile(r"^\s*BRN[\s\-_]*(?:[0-9A-Za-z][\s\-_]*){16}$", re.IGNORECASE)


def normalize_code(text: str | None) -> str | None:
    """The 16 code characters, or ``None`` when the text cannot be a code."""

    compact = _SEPARATORS.sub("", (text or "").translate(_CYRILLIC)).upper()
    if len(compact) == len(CODE_PREFIX) + CODE_LENGTH and compact.startswith(CODE_PREFIX):
        compact = compact[len(CODE_PREFIX) :]
    compact = compact.translate(_LOOKALIKES)
    if len(compact) != CODE_LENGTH or any(character not in _ALPHABET for character in compact):
        return None
    return compact


def looks_like_code(text: str | None) -> bool:
    """A message that is a code even when the user did not press "enter code".

    Only the full ``BRN-…`` shape counts: a bare 16-letter word in an ordinary
    message must reach the model, not the redeemer.
    """

    return bool(_PREFIXED.match(text or "")) and normalize_code(text) is not None


# Four groups of four after the prefix, with any spacing around the separators:
# "BRN-AB12-CD34-EF56-GH78", "brn ab12cd34 ef56gh78", "BRN - AB12 - ...".
_EMBEDDED = re.compile(
    r"(?<![0-9A-Za-z])BRN(?:[\s\-_]*[0-9A-Za-z]{4}){4}(?![0-9A-Za-z])", re.IGNORECASE
)
# The same code with the prefix cut off, as a buyer copies it out of a receipt:
# four dash-joined groups of four. Only dashes count as separators here, so
# four ordinary words in a sentence never match; a hit also needs a letter and a
# digit (``_mixed``), so a card number or a date range is not taken for a code.
_BARE = re.compile(
    r"(?<![0-9A-Za-z\-])[0-9A-Za-z]{4}(?:[ \t]*-[ \t]*[0-9A-Za-z]{4}){3}(?![0-9A-Za-z\-])"
)
# Letters a phone keyboard swaps in: Cyrillic А, В, Е, К, М, Н, О, Р, С, Т, Х.
_CYRILLIC = str.maketrans("АВЕКМНОРСТХавекмнорстх", "ABEKMHOPCTXabekmhopctx")
# A buyer may paste the whole receipt; more than this is not a list of codes.
MAX_CODES_PER_MESSAGE = 5


def find_codes(text: str | None) -> list[str]:
    """Every code in a message, e.g. "my code: BRN-AB12-...", as normalized codes.

    A message with a code in it is a credential, whatever else it says: the bot
    redeems it and never forwards it to a model.
    """

    found: list[str] = []
    for match in _code_matches(text):
        code = normalize_code(match)
        if code is not None and code not in found:
            found.append(code)
    return found


def contains_code(text: str | None) -> bool:
    return bool(_code_matches(text))


def _mixed(raw: str) -> bool:
    return any(c.isdigit() for c in raw) and any(c.isalpha() for c in raw)


def _code_matches(text: str | None) -> list[str]:
    plain = (text or "").translate(_CYRILLIC)
    matches = [match.group(0) for match in _EMBEDDED.finditer(plain)]
    for match in _BARE.finditer(plain):
        raw = match.group(0)
        if _mixed(raw) and normalize_code(raw) is not None:
            matches.append(raw)
    return matches


def generate_code() -> str:
    # A letter and a digit in every code, so it is still recognised when the
    # buyer pastes it without the prefix (see ``_BARE``).
    raw = ""
    while not _mixed(raw):
        raw = "".join(secrets.choice(_ALPHABET) for _ in range(CODE_LENGTH))
    groups = "-".join(raw[index : index + 4] for index in range(0, CODE_LENGTH, 4))
    return f"{CODE_PREFIX}-{groups}"


def hash_code(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("ascii")).hexdigest()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS access_codes (
    code_hash TEXT PRIMARY KEY,
    days INTEGER NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    redeemed_by INTEGER,
    redeemed_at REAL
);
CREATE TABLE IF NOT EXISTS access_grants (
    chat_id INTEGER PRIMARY KEY,
    paid_until REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class CodeRecord:
    code_hash: str
    days: int
    note: str
    created_at: float
    redeemed_by: int | None
    redeemed_at: float | None


class AccessStore:
    """SQLite tables for codes and grants; safe to share with the owner's CLI.

    Every write is one ``BEGIN IMMEDIATE`` transaction, so a code redeemed from
    two chats at the same moment - or by the bot while the CLI writes - is
    granted exactly once.
    """

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(
            path, check_same_thread=False, isolation_level=None, timeout=10
        )
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA)

    def _write(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            result = operation(self._conn)
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")
        return result

    def create_codes(
        self, days: int, count: int = 1, *, note: str = "", now: float | None = None
    ) -> list[str]:
        if not 1 <= days <= MAX_CODE_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_CODE_DAYS}")
        if not 1 <= count <= MAX_CODES_PER_BATCH:
            raise ValueError(f"count must be between 1 and {MAX_CODES_PER_BATCH}")
        created = time.time() if now is None else now
        codes = [generate_code() for _ in range(count)]

        def insert(conn: sqlite3.Connection) -> None:
            conn.executemany(
                "INSERT INTO access_codes (code_hash, days, note, created_at) VALUES (?, ?, ?, ?)",
                [
                    (hash_code(normalize_code(code) or ""), days, note[:80], created)
                    for code in codes
                ],
            )

        self._write(insert)
        return codes

    def _extend(self, conn: sqlite3.Connection, chat_id: int, days: int, now: float) -> float:
        row = conn.execute(
            "SELECT paid_until FROM access_grants WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        # A second code bought before the first ran out adds to it, not over it.
        until = max(now, row[0] if row else 0.0) + days * _SECONDS_PER_DAY
        conn.execute(
            "INSERT INTO access_grants (chat_id, paid_until, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(chat_id) DO UPDATE SET paid_until = excluded.paid_until, "
            "updated_at = excluded.updated_at",
            (chat_id, until, now),
        )
        return until

    def redeem(self, code: str, chat_id: int, *, now: float | None = None) -> float | None:
        """Grant the code's days to the chat; ``None`` for an unknown or used code."""

        normalized = normalize_code(code)
        if normalized is None:
            return None
        digest = hash_code(normalized)
        moment = time.time() if now is None else now

        def spend(conn: sqlite3.Connection) -> float | None:
            row = conn.execute(
                "SELECT days FROM access_codes WHERE code_hash = ? AND redeemed_by IS NULL",
                (digest,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE access_codes SET redeemed_by = ?, redeemed_at = ? WHERE code_hash = ?",
                (chat_id, moment, digest),
            )
            return self._extend(conn, chat_id, int(row[0]), moment)

        return self._write(spend)

    def grant(self, chat_id: int, days: int, *, now: float | None = None) -> float:
        """Owner's own grant (no code): extends like a redeemed code would."""

        if not 1 <= days <= MAX_CODE_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_CODE_DAYS}")
        moment = time.time() if now is None else now
        return self._write(lambda conn: self._extend(conn, chat_id, days, moment))

    def revoke(self, chat_id: int) -> bool:
        def delete(conn: sqlite3.Connection) -> bool:
            return (
                conn.execute("DELETE FROM access_grants WHERE chat_id = ?", (chat_id,)).rowcount > 0
            )

        return self._write(delete)

    def paid_until(self, chat_id: int) -> float:
        row = self._conn.execute(
            "SELECT paid_until FROM access_grants WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return float(row[0]) if row else 0.0

    def codes(self) -> list[CodeRecord]:
        rows = self._conn.execute(
            "SELECT code_hash, days, note, created_at, redeemed_by, redeemed_at "
            "FROM access_codes ORDER BY created_at"
        ).fetchall()
        return [CodeRecord(*row) for row in rows]

    def close(self) -> None:
        self._conn.close()


class AsyncAccessStore:
    """The store off the event loop, one call at a time over one connection."""

    def __init__(self, store: AccessStore) -> None:
        self._store = store
        self._lock = asyncio.Lock()

    async def paid_until(self, chat_id: int) -> float:
        async with self._lock:
            return await asyncio.to_thread(self._store.paid_until, chat_id)

    async def redeem(self, code: str, chat_id: int) -> float | None:
        async with self._lock:
            return await asyncio.to_thread(self._store.redeem, code, chat_id)

    async def close(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._store.close)


class AttemptLimiter:
    """Wrong codes per chat: a few typos are fine, a guessing loop is not."""

    def __init__(
        self,
        limit: int = 5,
        window_seconds: float = 600.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._max_keys = max_keys
        self._failures: dict[int, list[float]] = {}

    def _recent(self, key: int) -> list[float]:
        horizon = self._clock() - self._window
        recent = [moment for moment in self._failures.get(key, ()) if moment > horizon]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def blocked(self, key: int) -> bool:
        return len(self._recent(key)) >= self._limit

    def fail(self, key: int) -> None:
        if len(self._failures) >= self._max_keys and key not in self._failures:
            for stale in list(self._failures):
                self._recent(stale)
        self._failures.setdefault(key, []).append(self._clock())

    def reset(self, key: int) -> None:
        self._failures.pop(key, None)
