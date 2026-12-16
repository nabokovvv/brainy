"""Content-free weekly usage aggregates for Brainy.

Stored: integer counters per ISO week and, for distinct-user counts, a
week-scoped HMAC tag per active chat. No Telegram IDs, texts, URLs or prompts
touch the disk. The HMAC key is derived per week from a local secret (mode
0600), so tags of different weeks cannot be linked, and the tags of a week are
deleted as soon as its report is committed. Only the aggregate snapshot of a
sent report is kept (14 days) to show week-over-week changes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

COUNTERS = (
    "questions",
    "question_errors",
    "search_searxng",
    "search_paid_fallback",
    "search_cache",
    "search_errors",
    "reminders_created",
    "tasks_created",
    "tasks_completed",
    "monitors_created",
    "images_sent",
    "files_sent",
    "likes",
    "dislikes",
)
_KEEP_REPORTS_DAYS = 14

_SCHEMA = """
CREATE TABLE IF NOT EXISTS counters (
    week TEXT NOT NULL, name TEXT NOT NULL, value INTEGER NOT NULL,
    PRIMARY KEY (week, name)
);
CREATE TABLE IF NOT EXISTS active_users (
    week TEXT NOT NULL, digest TEXT NOT NULL, tier TEXT NOT NULL,
    PRIMARY KEY (week, digest)
);
CREATE TABLE IF NOT EXISTS reports (
    week TEXT PRIMARY KEY, snapshot TEXT NOT NULL
);
"""


def week_start(value: float | datetime | date | None = None) -> date:
    """Monday (UTC) of the week that contains ``value``."""

    if value is None:
        day = datetime.now(timezone.utc).date()
    elif isinstance(value, datetime):
        day = value.astimezone(timezone.utc).date() if value.tzinfo else value.date()
    elif isinstance(value, date):
        day = value
    else:
        day = datetime.fromtimestamp(value, timezone.utc).date()
    return day - timedelta(days=day.weekday())


def _key(week: str | date) -> str:
    return week.isoformat() if isinstance(week, date) else week


class WeeklyAnalytics:
    def __init__(
        self,
        path: str | os.PathLike[str],
        key_path: str | os.PathLike[str],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self.key_path = Path(key_path).expanduser()
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self._secret = self._load_secret()
        self._db = sqlite3.connect(self.path, timeout=5)
        os.chmod(self.path, 0o600)
        self._db.execute("PRAGMA journal_mode=WAL")
        # Deleted pseudonymous tags must not linger in free pages.
        self._db.execute("PRAGMA secure_delete=ON")
        self._db.executescript(_SCHEMA)

    def _load_secret(self) -> bytes:
        try:
            secret = self.key_path.read_bytes()
        except FileNotFoundError:
            secret = secrets.token_bytes(32)
            fd = os.open(self.key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(secret)
                stream.flush()
                os.fsync(stream.fileno())
        if len(secret) != 32:
            raise ValueError("analytics secret has an invalid length")
        os.chmod(self.key_path, 0o600)
        return secret

    def current_week(self) -> date:
        return week_start(self._clock())

    # -- writing ---------------------------------------------------------

    def record(self, name: str, amount: int = 1) -> None:
        if name not in COUNTERS or amount <= 0:
            return
        self._db.execute(
            "INSERT INTO counters(week, name, value) VALUES (?, ?, ?) "
            "ON CONFLICT(week, name) DO UPDATE SET value = value + excluded.value",
            (self.current_week().isoformat(), name, amount),
        )
        self._db.commit()

    def active(self, chat_id: int | str | None, *, paid: bool) -> None:
        """Mark a chat as active this week. The first tier seen in a week wins."""

        if chat_id is None:
            return
        week = self.current_week().isoformat()
        week_key = hmac.new(self._secret, week.encode(), hashlib.sha256).digest()
        digest = hmac.new(week_key, str(chat_id).encode(), hashlib.sha256).hexdigest()
        self._db.execute(
            "INSERT OR IGNORE INTO active_users(week, digest, tier) VALUES (?, ?, ?)",
            (week, digest, "paid" if paid else "free"),
        )
        self._db.commit()

    # -- reading ---------------------------------------------------------

    def snapshot(self, week: str | date) -> dict[str, int]:
        key = _key(week)
        result = {name: 0 for name in COUNTERS}
        result.update(
            dict(self._db.execute("SELECT name, value FROM counters WHERE week = ?", (key,)))
        )
        tiers = dict(
            self._db.execute(
                "SELECT tier, COUNT(*) FROM active_users WHERE week = ? GROUP BY tier", (key,)
            )
        )
        result["free"] = tiers.get("free", 0)
        result["paid"] = tiers.get("paid", 0)
        result["active"] = result["free"] + result["paid"]
        return result

    def has_report(self, week: str | date) -> bool:
        row = self._db.execute("SELECT 1 FROM reports WHERE week = ?", (_key(week),)).fetchone()
        return row is not None

    def _previous(self, week: date) -> dict[str, int] | None:
        row = self._db.execute(
            "SELECT snapshot FROM reports WHERE week = ?",
            ((week - timedelta(days=7)).isoformat(),),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def format_report(self, week: date) -> str:
        current = self.snapshot(week)
        previous = self._previous(week)

        def delta(key: str) -> str:
            if previous is None:
                return ""
            return f" ({current[key] - previous.get(key, 0):+d})"

        def line(label: str, key: str) -> str:
            return f"• {label}: {current[key]}{delta(key)}"

        end = week + timedelta(days=6)
        lines = [
            f"🧠 Brainy — недельная сводка\n{week:%d.%m} – {end:%d.%m.%Y}",
            "",
            "👥 Пользователи",
            line("Активные", "active"),
            line("Бесплатные", "free"),
            line("Платные", "paid"),
            "",
            "💬 Использование",
            line("Ответов запрошено", "questions"),
            line("Ошибок ответа", "question_errors"),
            "",
            "🔎 Поиск",
            line("SearXNG", "search_searxng"),
            line("Платный fallback", "search_paid_fallback"),
            line("Из кэша", "search_cache"),
            line("Ошибок поиска", "search_errors"),
            "",
            "⏰ Задачи",
            line("Напоминаний создано", "reminders_created"),
            line("Запросов по расписанию создано", "tasks_created"),
            line("Мониторингов страниц создано", "monitors_created"),
            line("Сработало", "tasks_completed"),
            "",
            "🎨 Результаты",
            line("Картинок отправлено", "images_sent"),
            line("Файлов отправлено", "files_sent"),
            "",
            "👍 Оценки ответов",
            line("Лайков", "likes"),
            line("Дизлайков", "dislikes"),
        ]
        if previous is None:
            lines += ["", "Первая сводка — сравнение появится со следующей недели."]
        lines += ["", "Только агрегаты: тексты и Telegram ID не сохраняются."]
        return "\n".join(lines)

    # -- closing a week --------------------------------------------------

    def commit_report(self, week: date) -> None:
        """Keep the aggregate snapshot, erase the user tags and old counters."""

        key = _key(week)
        self._db.execute(
            "INSERT OR IGNORE INTO reports(week, snapshot) VALUES (?, ?)",
            (key, json.dumps(self.snapshot(key), separators=(",", ":"))),
        )
        self._db.execute("DELETE FROM active_users WHERE week <= ?", (key,))
        self._db.execute("DELETE FROM counters WHERE week <= ?", (key,))
        cutoff = (week - timedelta(days=_KEEP_REPORTS_DAYS)).isoformat()
        self._db.execute("DELETE FROM reports WHERE week < ?", (cutoff,))
        self._db.commit()
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def drop_stale_tags(self, keep_from: date) -> None:
        """Erase tags of weeks that will never be reported (a report that stalled)."""

        self._db.execute("DELETE FROM active_users WHERE week < ?", (keep_from.isoformat(),))
        self._db.commit()

    def has_data(self, week: str | date) -> bool:
        snap = self.snapshot(week)
        return any(snap.values())

    def close(self) -> None:
        self._db.close()
