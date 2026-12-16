"""Scheduled tasks: what a chat asked to receive later, and when it is due.

Kinds: the reminder (the user's own text sent back at a time, no model call)
and the scheduled request (the bot carries out a request at a time and sends
the result; with or without web search), and the page watch (the bot reads a
web page once a day and asks the model only when its text changed).

The task text is user content kept on disk by the owner's explicit decision: it
lives until the task is deleted and is never logged. Nothing here imports
Telegram: the runner is handed a ``send`` callable and an access check, so the
whole schedule can be tested with a fake clock.

Tasks run one at a time, in due order. Twenty reminders set for 07:00 therefore
go out one after another from 07:00 on, which is both the spread the chat is
promised ("around 07:00") and the memory bound: one task in flight, ever.
"""

from __future__ import annotations

import asyncio
import calendar
import hashlib
import json
import logging
import math
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import TypeVar
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

KIND_REMINDER = "reminder"
# A request the model carries out on a schedule; "_web" may search (at most
# twice a run), the other answers from the model alone.
KIND_REQUEST_WEB = "request_web"
KIND_REQUEST = "request"
# A web page checked on a schedule; the model is asked only when its text changed.
KIND_MONITOR = "monitor"
KINDS_GENERATED = (KIND_REQUEST_WEB, KIND_REQUEST, KIND_MONITOR)
# Kinds that share one allowance: requests without the web and page watches
# are the "two without search" of the owner's plan.
LIMIT_GROUPS: Mapping[str, tuple[str, ...]] = {
    KIND_REMINDER: (KIND_REMINDER,),
    KIND_REQUEST_WEB: (KIND_REQUEST_WEB,),
    KIND_REQUEST: (KIND_REQUEST, KIND_MONITOR),
    KIND_MONITOR: (KIND_REQUEST, KIND_MONITOR),
}
# Tasks of one group a chat may hold, paused ones included.
LIMITS: Mapping[str, int] = {
    KIND_REMINDER: 10,
    KIND_REQUEST_WEB: 1,
    KIND_REQUEST: 2,
    KIND_MONITOR: 2,
}
# Runs of one kind a chat may start within RUN_WINDOW_SECONDS, whatever its
# tasks are: deleting a task and setting it again must not buy another model
# call or search. The window is a little under a day, so a daily task that runs
# late one day, or an hour early across a DST change, still runs the next.
DAILY_RUNS: Mapping[str, int] = {KIND_REQUEST_WEB: 1, KIND_REQUEST: 2, KIND_MONITOR: 2}
RUN_WINDOW_SECONDS = 20 * 3600.0

REPEAT_ONCE = "once"
REPEAT_DAILY = "daily"
REPEAT_WEEKLY = "weekly"
REPEAT_MONTHLY = "monthly"
REPEAT_INTERVAL = "interval"
REPEATS = (REPEAT_ONCE, REPEAT_DAILY, REPEAT_WEEKLY, REPEAT_MONTHLY, REPEAT_INTERVAL)

STATUS_ACTIVE = "active"
STATUS_PAUSED = "paused"
# A one-off that was claimed for sending; the row goes once it is delivered.
STATUS_DONE = "done"

PAUSE_USER = "user"
PAUSE_ACCESS = "access"
PAUSE_BLOCKED = "blocked"
PAUSE_ERROR = "error"

MAX_TEXT_CHARS = 500
MIN_INTERVAL_MINUTES = 60
MAX_INTERVAL_MINUTES = 7 * 24 * 60
MAX_AHEAD_SECONDS = 366 * 86_400.0
# A recurring task that is this late (the bot was down) is skipped, not sent at
# a time that no longer means anything. A one-off is sent however late it is.
MAX_LATE_SECONDS = 3 * 3600.0
RETRY_SECONDS = 300.0
MAX_FAILS = 3
# Tasks paused because the access ran out wait this long for a new code.
ACCESS_PAUSE_KEEP_SECONDS = 30 * 86_400.0
_DONE_KEEP_SECONDS = 86_400.0
_HOUSEKEEPING_SECONDS = 600.0

_TIME = re.compile(r"^([01]?\d|2[0-3])[:.]([0-5]\d)$")
_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ZONE = re.compile(r"^[A-Za-z_]+(/[A-Za-z0-9_+\-]+){0,2}$")

_T = TypeVar("_T")


class ScheduleError(ValueError):
    """A schedule the model asked for cannot be built; the text is for the model."""


class TaskBlocked(Exception):
    """The chat cannot be written to any more (the user blocked the bot)."""


class TaskGaveUp(Exception):
    """The task cannot go on (a watched page has been gone for days): pause it now.

    The sender raises it after telling the chat why; the runner only pauses.
    """


def valid_timezone(name: object) -> str | None:
    """The IANA zone name if it exists on this machine, else ``None``."""

    if not isinstance(name, str):
        return None
    name = name.strip()
    if not name or len(name) > 64 or not _ZONE.match(name):
        return None
    try:
        ZoneInfo(name)
    except Exception:
        return None
    return name


@dataclass(frozen=True, slots=True)
class Schedule:
    repeat: str
    at: float = 0.0  # once: the moment, epoch seconds
    hour: int = 0
    minute: int = 0
    weekdays: tuple[int, ...] = ()  # weekly: ISO days, 1 = Monday
    day: int = 0  # monthly: 1..31, clamped to the month's last day
    every_minutes: int = 0  # interval

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> "Schedule":
        data = json.loads(raw)
        return cls(
            repeat=str(data["repeat"]),
            at=float(data.get("at") or 0.0),
            hour=int(data.get("hour") or 0),
            minute=int(data.get("minute") or 0),
            weekdays=tuple(int(day) for day in data.get("weekdays") or ()),
            day=int(data.get("day") or 0),
            every_minutes=int(data.get("every_minutes") or 0),
        )


def _zone(tz: str) -> ZoneInfo:
    return ZoneInfo(tz or "UTC")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _drop_orphan_pages(conn: sqlite3.Connection) -> None:
    # A page is kept exactly as long as its task.
    conn.execute("DELETE FROM task_pages WHERE task_id NOT IN (SELECT id FROM tasks)")


def next_run(
    schedule: Schedule, tz: str, after: float, *, anchor: float | None = None
) -> float | None:
    """The first run strictly after ``after``; ``None`` when there is none.

    ``anchor`` is the previous planned run of an interval task: counting from
    it, not from the moment the task actually ran, keeps "every 2 hours" from
    drifting by the time each run waited in the queue.
    """

    if schedule.repeat == REPEAT_ONCE:
        return schedule.at if schedule.at > after else None
    if schedule.repeat == REPEAT_INTERVAL:
        step = schedule.every_minutes * 60.0
        if step <= 0:
            return None
        base = after if anchor is None else anchor
        if base + step > after:
            return base + step
        return base + (math.floor((after - base) / step) + 1) * step
    zone = _zone(tz)
    day = datetime.fromtimestamp(after, zone).date()
    for _ in range(400):
        matches = True
        if schedule.repeat == REPEAT_WEEKLY:
            matches = day.isoweekday() in schedule.weekdays
        elif schedule.repeat == REPEAT_MONTHLY:
            matches = day.day == min(schedule.day, calendar.monthrange(day.year, day.month)[1])
        if matches:
            moment = datetime(
                day.year, day.month, day.day, schedule.hour, schedule.minute, tzinfo=zone
            ).timestamp()
            if moment > after:
                return moment
        day += timedelta(days=1)
    return None


def _int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        return int(value)
    return None


def parse_schedule(arguments: Mapping[str, object], tz: str | None, now: float) -> Schedule:
    """Build a schedule from tool arguments; ``tz`` is ``None`` when unknown."""

    repeat = str(arguments.get("repeat") or REPEAT_ONCE).strip().lower()
    if repeat not in REPEATS:
        raise ScheduleError(f"error: 'repeat' must be one of: {', '.join(REPEATS)}.")

    if repeat == REPEAT_INTERVAL:
        hours = _int(arguments.get("interval_hours"))
        if hours is None or not MIN_INTERVAL_MINUTES <= hours * 60 <= MAX_INTERVAL_MINUTES:
            raise ScheduleError(
                "error: 'interval_hours' must be a whole number from 1 to 168; "
                "a reminder cannot repeat more often than once an hour."
            )
        return Schedule(repeat=repeat, every_minutes=hours * 60)

    minutes = _int(arguments.get("in_minutes"))
    if repeat == REPEAT_ONCE and minutes is not None:
        if not 1 <= minutes * 60 <= MAX_AHEAD_SECONDS:
            raise ScheduleError("error: 'in_minutes' must be between 1 minute and one year.")
        return Schedule(repeat=repeat, at=now + minutes * 60.0)

    match = _TIME.match(str(arguments.get("time") or "").strip())
    if match is None:
        raise ScheduleError("error: 'time' must be the user's local time as HH:MM, e.g. 09:00.")
    hour, minute = int(match.group(1)), int(match.group(2))
    if tz is None:
        raise ScheduleError(
            "error: the user's time zone is not known. Ask which city they are in, then call "
            "again with 'timezone' set to its IANA name, e.g. Europe/Berlin."
        )

    if repeat == REPEAT_DAILY:
        return Schedule(repeat=repeat, hour=hour, minute=minute)
    if repeat == REPEAT_WEEKLY:
        raw_days = arguments.get("weekdays")
        raw_list = list(raw_days) if isinstance(raw_days, (list, tuple)) else []
        days = {day for day in map(_int, raw_list) if day is not None and 1 <= day <= 7}
        if not raw_list or len(days) != len(set(map(str, raw_list))):
            raise ScheduleError("error: 'weekdays' must list days as numbers, 1 = Monday.")
        return Schedule(repeat=repeat, hour=hour, minute=minute, weekdays=tuple(sorted(days)))
    if repeat == REPEAT_MONTHLY:
        day = _int(arguments.get("day_of_month"))
        if day is None or not 1 <= day <= 31:
            raise ScheduleError("error: 'day_of_month' must be a number from 1 to 31.")
        return Schedule(repeat=repeat, hour=hour, minute=minute, day=day)

    # Once, at a clock time: an explicit date, a day offset, or the nearest one.
    zone = _zone(tz)
    today = datetime.fromtimestamp(now, zone).date()
    offset = _int(arguments.get("days_from_today"))
    date_text = str(arguments.get("date") or "").strip()
    explicit = bool(date_text) or offset is not None
    if date_text:
        parsed = _DATE.match(date_text)
        try:
            if parsed is None:
                raise ValueError
            day_ = today.replace(
                year=int(parsed.group(1)), month=int(parsed.group(2)), day=int(parsed.group(3))
            )
        except ValueError:
            raise ScheduleError("error: 'date' must be a real date as YYYY-MM-DD.") from None
    elif offset is not None:
        if not 0 <= offset <= 366:
            raise ScheduleError("error: 'days_from_today' must be between 0 and 366.")
        day_ = today + timedelta(days=offset)
    else:
        day_ = today
    moment = datetime(day_.year, day_.month, day_.day, hour, minute, tzinfo=zone).timestamp()
    if moment <= now and not explicit:
        day_ += timedelta(days=1)
        moment = datetime(day_.year, day_.month, day_.day, hour, minute, tzinfo=zone).timestamp()
    if moment <= now:
        raise ScheduleError("error: that time has already passed for the user. Ask for a new one.")
    if moment - now > MAX_AHEAD_SECONDS:
        raise ScheduleError("error: a reminder can be set at most one year ahead.")
    return Schedule(repeat=repeat, at=moment)


def describe(schedule: Schedule, tz: str, phrase: Callable[..., str], *, now: float) -> str:
    """The schedule in the user's words; ``phrase(key, **values)`` translates.

    Dates and times are written as numbers, so only the few words around them
    need a translation. A one-off in a chat whose zone is not known is shown as
    the time left, because a UTC clock time would mean nothing to the user.
    """

    clock = f"{schedule.hour:02d}:{schedule.minute:02d}"
    if schedule.repeat == REPEAT_INTERVAL:
        return phrase("task_when_interval", hours=schedule.every_minutes // 60)
    if schedule.repeat == REPEAT_ONCE:
        if not tz:
            left = max(1, math.ceil((schedule.at - now) / 60.0))
            if left < 60:
                return phrase("task_when_in_minutes", minutes=left)
            return phrase("task_when_in_hours", hours=left // 60, minutes=left % 60)
        moment = datetime.fromtimestamp(schedule.at, _zone(tz))
        return f"{moment:%Y-%m-%d %H:%M} ({tz})"
    if schedule.repeat == REPEAT_DAILY:
        text = phrase("task_when_daily", time=clock)
    elif schedule.repeat == REPEAT_WEEKLY:
        names = [name.strip() for name in phrase("task_weekdays").split(",")]
        days = ", ".join(
            names[day - 1] if len(names) == 7 else str(day) for day in schedule.weekdays
        )
        text = phrase("task_when_weekly", days=days, time=clock)
    else:
        text = phrase("task_when_monthly", day=schedule.day, time=clock)
    return f"{text} ({tz or 'UTC'})"


@dataclass(frozen=True, slots=True)
class Task:
    id: int
    chat_id: int
    kind: str
    text: str
    schedule: Schedule
    tz: str
    lang: str
    next_run: float | None
    status: str
    pause_reason: str
    fails: int
    # The watched page of a monitor; empty for other kinds.
    url: str = ""


@dataclass(frozen=True, slots=True)
class PageSnapshot:
    text: str
    hash: str
    # Checks in a row that could not read the page.
    fails: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    schedule TEXT NOT NULL,
    tz TEXT NOT NULL DEFAULT '',
    lang TEXT NOT NULL DEFAULT 'en',
    next_run REAL,
    status TEXT NOT NULL DEFAULT 'active',
    pause_reason TEXT NOT NULL DEFAULT '',
    paused_at REAL,
    fails INTEGER NOT NULL DEFAULT 0,
    last_run REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tasks_due ON tasks (status, next_run);
CREATE INDEX IF NOT EXISTS tasks_chat ON tasks (chat_id);
CREATE TABLE IF NOT EXISTS task_prefs (
    chat_id INTEGER PRIMARY KEY,
    tz TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS task_pages (
    task_id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    hash TEXT NOT NULL,
    fails INTEGER NOT NULL DEFAULT 0,
    checked_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS task_runs (
    chat_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS task_runs_chat ON task_runs (chat_id, kind, at);
"""
_COLUMNS = "id, chat_id, kind, text, schedule, tz, lang, next_run, status, pause_reason, fails, url"


def _task(row: tuple) -> Task:
    return Task(
        id=row[0],
        chat_id=row[1],
        kind=row[2],
        text=row[3],
        schedule=Schedule.from_json(row[4]),
        tz=row[5],
        lang=row[6],
        next_run=row[7],
        status=row[8],
        pause_reason=row[9],
        fails=row[10],
        url=row[11] or "",
    )


class TaskStore:
    """SQLite table of tasks; every write is one ``BEGIN IMMEDIATE`` transaction."""

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(
            path, check_same_thread=False, isolation_level=None, timeout=10
        )
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.executescript(_SCHEMA)
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(tasks)")}
        if "url" not in columns:
            # A file from release 1 or 2.
            self._conn.execute("ALTER TABLE tasks ADD COLUMN url TEXT NOT NULL DEFAULT ''")

    def _write(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            result = operation(self._conn)
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")
        return result

    def get(self, task_id: int) -> Task | None:
        row = self._conn.execute(
            f"SELECT {_COLUMNS} FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return _task(row) if row else None

    def add(
        self,
        chat_id: int,
        kind: str,
        text: str,
        schedule: Schedule,
        tz: str,
        lang: str,
        *,
        now: float,
        url: str = "",
        page: str | None = None,
    ) -> Task | None:
        """Store the task; ``None`` when the chat is at its limit or nothing is due.

        ``page`` is a monitor's first reading of its page, the baseline the
        first check compares with; it is stored in the same transaction.
        """

        first = next_run(schedule, tz, now)
        if first is None:
            return None

        def insert(conn: sqlite3.Connection) -> int | None:
            if self._held(conn, chat_id, kind) >= LIMITS[kind]:
                return None
            cursor = conn.execute(
                "INSERT INTO tasks (chat_id, kind, text, schedule, tz, lang, next_run, "
                "created_at, url) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chat_id,
                    kind,
                    text[:MAX_TEXT_CHARS],
                    schedule.to_json(),
                    tz,
                    lang,
                    first,
                    now,
                    url,
                ),
            )
            if page is not None:
                conn.execute(
                    "INSERT INTO task_pages (task_id, text, hash, fails, checked_at) "
                    "VALUES (?, ?, ?, 0, ?)",
                    (cursor.lastrowid, page, _hash(page), now),
                )
            return cursor.lastrowid

        task_id = self._write(insert)
        return self.get(task_id) if task_id is not None else None

    @staticmethod
    def _held(conn: sqlite3.Connection, chat_id: int, kind: str) -> int:
        group = LIMIT_GROUPS[kind]
        return conn.execute(
            f"SELECT COUNT(*) FROM tasks WHERE chat_id = ? AND status != ? "
            f"AND kind IN ({', '.join('?' * len(group))})",
            (chat_id, STATUS_DONE, *group),
        ).fetchone()[0]

    def count(self, chat_id: int, kind: str) -> int:
        """Tasks the chat holds against ``kind``'s limit (its whole group)."""

        return self._held(self._conn, chat_id, kind)

    def page(self, task_id: int) -> PageSnapshot | None:
        row = self._conn.execute(
            "SELECT text, hash, fails FROM task_pages WHERE task_id = ?", (task_id,)
        ).fetchone()
        return PageSnapshot(row[0], row[1], int(row[2])) if row else None

    def save_page(self, task_id: int, text: str, *, now: float) -> None:
        """The page as read now becomes the baseline; the read failures are reset."""

        self._write(
            lambda conn: conn.execute(
                "INSERT INTO task_pages (task_id, text, hash, fails, checked_at) "
                "VALUES (?, ?, ?, 0, ?) ON CONFLICT(task_id) DO UPDATE SET "
                "text = excluded.text, hash = excluded.hash, fails = 0, "
                "checked_at = excluded.checked_at",
                (task_id, text, _hash(text), now),
            )
        )

    def page_failed(self, task_id: int, *, now: float) -> int:
        """Count one check that could not read the page; returns the count in a row."""

        def run(conn: sqlite3.Connection) -> int:
            conn.execute(
                "UPDATE task_pages SET fails = fails + 1, checked_at = ? WHERE task_id = ?",
                (now, task_id),
            )
            row = conn.execute(
                "SELECT fails FROM task_pages WHERE task_id = ?", (task_id,)
            ).fetchone()
            return int(row[0]) if row else 0

        return self._write(run)

    def list(self, chat_id: int) -> list[Task]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM tasks WHERE chat_id = ? AND status != ? ORDER BY id",
            (chat_id, STATUS_DONE),
        ).fetchall()
        return [_task(row) for row in rows]

    def delete(self, chat_id: int, task_id: int) -> bool:
        def run(conn: sqlite3.Connection) -> bool:
            gone = (
                conn.execute(
                    "DELETE FROM tasks WHERE id = ? AND chat_id = ?", (task_id, chat_id)
                ).rowcount
                > 0
            )
            _drop_orphan_pages(conn)
            return gone

        return self._write(run)

    def pause(self, chat_id: int, task_id: int, reason: str, *, now: float) -> bool:
        return self._write(
            lambda conn: (
                conn.execute(
                    "UPDATE tasks SET status = ?, pause_reason = ?, paused_at = ? "
                    "WHERE id = ? AND chat_id = ? AND status = ?",
                    (STATUS_PAUSED, reason, now, task_id, chat_id, STATUS_ACTIVE),
                ).rowcount
                > 0
            )
        )

    def pause_chat(self, chat_id: int, reason: str, *, now: float) -> int:
        return self._write(
            lambda conn: (
                conn.execute(
                    "UPDATE tasks SET status = ?, pause_reason = ?, paused_at = ? "
                    "WHERE chat_id = ? AND status = ?",
                    (STATUS_PAUSED, reason, now, chat_id, STATUS_ACTIVE),
                ).rowcount
            )
        )

    def _resume(self, conn: sqlite3.Connection, task: Task, now: float) -> bool:
        upcoming = next_run(task.schedule, task.tz, now)
        if upcoming is None:
            # A one-off whose moment passed while it was paused has nothing left to do.
            conn.execute("DELETE FROM tasks WHERE id = ?", (task.id,))
            return False
        conn.execute(
            "UPDATE tasks SET status = ?, pause_reason = '', paused_at = NULL, fails = 0, "
            "next_run = ? WHERE id = ?",
            (STATUS_ACTIVE, upcoming, task.id),
        )
        # A watch turned back on gets its full patience with the page again.
        conn.execute("UPDATE task_pages SET fails = 0 WHERE task_id = ?", (task.id,))
        return True

    def resume(self, chat_id: int, task_id: int, *, now: float) -> bool:
        def run(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                f"SELECT {_COLUMNS} FROM tasks WHERE id = ? AND chat_id = ? AND status = ?",
                (task_id, chat_id, STATUS_PAUSED),
            ).fetchone()
            return self._resume(conn, _task(row), now) if row else False

        return self._write(run)

    def resume_chat(self, chat_id: int, reason: str, *, now: float) -> int:
        def run(conn: sqlite3.Connection) -> int:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM tasks WHERE chat_id = ? AND status = ? "
                "AND pause_reason = ?",
                (chat_id, STATUS_PAUSED, reason),
            ).fetchall()
            return sum(self._resume(conn, _task(row), now) for row in rows)

        return self._write(run)

    def paused_chats(self, reason: str) -> list[int]:
        rows = self._conn.execute(
            "SELECT DISTINCT chat_id FROM tasks WHERE status = ? AND pause_reason = ?",
            (STATUS_PAUSED, reason),
        ).fetchall()
        return [row[0] for row in rows]

    def purge(self, *, now: float) -> int:
        """Drop one-offs that were sent and tasks that waited too long for access."""

        def run(conn: sqlite3.Connection) -> int:
            done = conn.execute(
                "DELETE FROM tasks WHERE status = ? AND last_run < ?",
                (STATUS_DONE, now - _DONE_KEEP_SECONDS),
            ).rowcount
            stale = conn.execute(
                "DELETE FROM tasks WHERE status = ? AND pause_reason = ? AND paused_at < ?",
                (STATUS_PAUSED, PAUSE_ACCESS, now - ACCESS_PAUSE_KEEP_SECONDS),
            ).rowcount
            conn.execute("DELETE FROM task_runs WHERE at < ?", (now - RUN_WINDOW_SECONDS,))
            _drop_orphan_pages(conn)
            return done + stale

        return self._write(run)

    def due(self, now: float, limit: int = 20, kinds: tuple[str, ...] = ()) -> list[Task]:
        """What is due, oldest first; only these ``kinds`` when given."""

        where = ""
        params: tuple = (STATUS_ACTIVE, now)
        if kinds:
            where = f" AND kind IN ({', '.join('?' * len(kinds))})"
            params += tuple(kinds)
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM tasks WHERE status = ? AND next_run <= ?{where} "
            "ORDER BY next_run, id LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [_task(row) for row in rows]

    def start_run(self, chat_id: int, kind: str, *, now: float) -> bool:
        """Count one run of ``kind`` for the chat; ``False`` when the window is full."""

        group = LIMIT_GROUPS[kind]

        def run(conn: sqlite3.Connection) -> bool:
            used = conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE chat_id = ? AND at > ? "
                f"AND kind IN ({', '.join('?' * len(group))})",
                (chat_id, now - RUN_WINDOW_SECONDS, *group),
            ).fetchone()[0]
            if used >= DAILY_RUNS[kind]:
                return False
            conn.execute(
                "INSERT INTO task_runs (chat_id, kind, at) VALUES (?, ?, ?)", (chat_id, kind, now)
            )
            return True

        return self._write(run)

    def claim(self, task: Task, *, now: float) -> bool:
        """Move the task to its next run before it is sent, so it is sent once.

        The ``next_run = ?`` guard makes the claim exclusive: a second runner, or
        a tick that overlapped this one, finds the row already moved.
        """

        upcoming = next_run(task.schedule, task.tz, now, anchor=task.next_run)

        def run(conn: sqlite3.Connection) -> bool:
            return (
                conn.execute(
                    "UPDATE tasks SET next_run = ?, last_run = ?, status = ? "
                    "WHERE id = ? AND status = ? AND next_run = ?",
                    (
                        upcoming,
                        now,
                        STATUS_ACTIVE if upcoming is not None else STATUS_DONE,
                        task.id,
                        STATUS_ACTIVE,
                        task.next_run,
                    ),
                ).rowcount
                > 0
            )

        return self._write(run)

    def delivered(self, task_id: int) -> None:
        def run(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM tasks WHERE id = ? AND status = ?", (task_id, STATUS_DONE))
            conn.execute("UPDATE tasks SET fails = 0 WHERE id = ?", (task_id,))

        self._write(run)

    def retry(self, task_id: int, *, at: float, now: float) -> int:
        """Put a task that failed to send back in the queue; returns its failures in a row."""

        def run(conn: sqlite3.Connection) -> int:
            row = conn.execute("SELECT fails FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return 0
            fails = int(row[0]) + 1
            if fails >= MAX_FAILS:
                conn.execute(
                    "UPDATE tasks SET fails = ?, status = ?, pause_reason = ?, paused_at = ? "
                    "WHERE id = ?",
                    (fails, STATUS_PAUSED, PAUSE_ERROR, now, task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET fails = ?, status = ?, next_run = ? WHERE id = ?",
                    (fails, STATUS_ACTIVE, at, task_id),
                )
            return fails

        return self._write(run)

    def get_tz(self, chat_id: int) -> str:
        row = self._conn.execute(
            "SELECT tz FROM task_prefs WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return str(row[0]) if row else ""

    def set_tz(self, chat_id: int, tz: str, *, now: float) -> None:
        self._write(
            lambda conn: conn.execute(
                "INSERT INTO task_prefs (chat_id, tz, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET tz = excluded.tz, "
                "updated_at = excluded.updated_at",
                (chat_id, tz, now),
            )
        )

    def close(self) -> None:
        self._conn.close()


class AsyncTaskStore:
    """The store off the event loop, one call at a time over one connection."""

    def __init__(self, store: TaskStore) -> None:
        self._store = store
        self._lock = asyncio.Lock()

    async def call(self, method: str, *args: object, **kwargs: object):
        async with self._lock:
            return await asyncio.to_thread(getattr(self._store, method), *args, **kwargs)

    async def close(self) -> None:
        await self.call("close")


class TaskRunner:
    """Sends what is due, one task at a time.

    ``send`` delivers one task and raises ``TaskBlocked`` when the chat is gone
    for good; any other exception is a failure to retry. ``has_access`` says
    whether the chat may still have tasks run for it. ``on_paused`` tells the
    chat that a task was paused after ``MAX_FAILS`` failures in a row;
    ``on_skipped`` that a run was skipped because the chat used up its runs of
    that kind (``DAILY_RUNS`` per ``RUN_WINDOW_SECONDS``). A run is counted when
    it starts, the first time only: a retry after a failed send is the same
    run, and ``MAX_FAILS`` bounds those.

    ``kinds`` limits the runner to some kinds, so model calls can run apart
    from reminders and a slow generation never holds a reminder back. Only the
    runner with ``housekeeping`` purges and resumes.
    """

    def __init__(
        self,
        store: AsyncTaskStore,
        *,
        send: Callable[[Task], Awaitable[None]],
        has_access: Callable[[int], Awaitable[bool]],
        on_paused: Callable[[Task], Awaitable[None]] | None = None,
        on_skipped: Callable[[Task], Awaitable[None]] | None = None,
        clock: Callable[[], float] = time.time,
        batch: int = 20,
        kinds: tuple[str, ...] = (),
        housekeeping: bool = True,
    ) -> None:
        self._store = store
        self._send = send
        self._has_access = has_access
        self._on_paused = on_paused
        self._on_skipped = on_skipped
        self._clock = clock
        self._batch = batch
        self._kinds = tuple(kinds)
        self._housekeeps = housekeeping
        self._busy = False
        self._housekept_at = 0.0

    async def tick(self) -> int:
        """Run everything that is due; returns how many tasks were sent."""

        if self._busy:
            # The previous tick is still sending: it will reach the new tasks itself.
            return 0
        self._busy = True
        try:
            if self._housekeeps:
                await self._housekeeping()
            sent = 0
            for task in await self._store.call("due", self._clock(), self._batch, self._kinds):
                sent += await self._run(task)
            return sent
        finally:
            self._busy = False

    async def _housekeeping(self) -> None:
        now = self._clock()
        if now - self._housekept_at < _HOUSEKEEPING_SECONDS:
            return
        self._housekept_at = now
        await self._store.call("purge", now=now)
        for chat_id in await self._store.call("paused_chats", PAUSE_ACCESS):
            try:
                if await self._has_access(chat_id):
                    await self._store.call("resume_chat", chat_id, PAUSE_ACCESS, now=now)
            except Exception as exc:
                logger.error("Task access check failed type=%s", type(exc).__name__)

    async def _run(self, task: Task) -> int:
        now = self._clock()
        try:
            allowed = await self._has_access(task.chat_id)
        except Exception as exc:
            # A broken access store must neither run nor pause anything.
            logger.error("Task access check failed type=%s", type(exc).__name__)
            return 0
        if not allowed:
            await self._store.call("pause_chat", task.chat_id, PAUSE_ACCESS, now=now)
            return 0
        if not await self._store.call("claim", task, now=now):
            return 0
        late = now - (task.next_run or now)
        if late > MAX_LATE_SECONDS and task.schedule.repeat != REPEAT_ONCE:
            logger.info("Task skipped as too late id=%s kind=%s", task.id, task.kind)
            return 0
        counted = task.kind in DAILY_RUNS and task.fails == 0
        if counted and not await self._store.call("start_run", task.chat_id, task.kind, now=now):
            logger.info("Task skipped, daily runs used id=%s kind=%s", task.id, task.kind)
            if self._on_skipped is not None:
                try:
                    await self._on_skipped(task)
                except TaskBlocked:
                    await self._store.call("pause_chat", task.chat_id, PAUSE_BLOCKED, now=now)
                except Exception as exc:
                    logger.warning("Task skip notice failed type=%s", type(exc).__name__)
            return 0
        try:
            await self._send(task)
        except TaskBlocked:
            await self._store.call("pause_chat", task.chat_id, PAUSE_BLOCKED, now=now)
            logger.info("Tasks paused, chat blocked the bot chat=%s", task.chat_id)
            return 0
        except TaskGaveUp:
            # The sender has told the chat why; only the pause is left to do.
            await self._store.call("pause", task.chat_id, task.id, PAUSE_ERROR, now=now)
            logger.info("Task paused, gave up id=%s kind=%s", task.id, task.kind)
            return 0
        except Exception as exc:
            fails = await self._store.call("retry", task.id, at=now + RETRY_SECONDS, now=now)
            logger.warning(
                "Task send failed id=%s kind=%s type=%s fails=%s",
                task.id,
                task.kind,
                type(exc).__name__,
                fails,
            )
            if fails >= MAX_FAILS and self._on_paused is not None:
                try:
                    await self._on_paused(task)
                except Exception as notice_exc:
                    # Best effort: the task is already paused either way.
                    logger.warning("Task pause notice failed type=%s", type(notice_exc).__name__)
            return 0
        await self._store.call("delivered", task.id)
        logger.info(
            "Task sent id=%s kind=%s late_s=%.0f took_s=%.1f",
            task.id,
            task.kind,
            late,
            self._clock() - now,
        )
        return 1


__all__ = [
    "DAILY_RUNS",
    "RUN_WINDOW_SECONDS",
    "KINDS_GENERATED",
    "KIND_MONITOR",
    "KIND_REMINDER",
    "KIND_REQUEST",
    "KIND_REQUEST_WEB",
    "LIMITS",
    "LIMIT_GROUPS",
    "MAX_TEXT_CHARS",
    "PAUSE_ACCESS",
    "PAUSE_BLOCKED",
    "PAUSE_ERROR",
    "PAUSE_USER",
    "REPEAT_DAILY",
    "REPEAT_INTERVAL",
    "REPEAT_MONTHLY",
    "REPEAT_ONCE",
    "REPEAT_WEEKLY",
    "STATUS_ACTIVE",
    "STATUS_PAUSED",
    "AsyncTaskStore",
    "PageSnapshot",
    "Schedule",
    "ScheduleError",
    "Task",
    "TaskBlocked",
    "TaskGaveUp",
    "TaskRunner",
    "TaskStore",
    "describe",
    "next_run",
    "parse_schedule",
    "valid_timezone",
]
