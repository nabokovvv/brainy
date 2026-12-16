import sqlite3
from datetime import date, datetime, timezone

import pytest

from brainy_core.weekly_analytics import COUNTERS, WeeklyAnalytics, week_start


def _ts(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


class Clock:
    def __init__(self, day: str) -> None:
        self.now = _ts(day)

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock("2026-12-16")  # Wednesday; week starts Monday 2026-12-14


@pytest.fixture
def analytics(tmp_path, clock):
    store = WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)
    yield store
    store.close()


def test_week_start_is_monday_utc():
    assert week_start(_ts("2026-12-16")) == date(2026, 12, 14)
    assert week_start(_ts("2026-12-20T23:59:59")) == date(2026, 12, 14)
    assert week_start(_ts("2026-12-21")) == date(2026, 12, 21)


def test_counters_accumulate_and_unknown_names_are_ignored(analytics):
    analytics.record("questions")
    analytics.record("questions", 2)
    analytics.record("not_a_counter")
    analytics.record("likes", 0)
    snap = analytics.snapshot(date(2026, 12, 14))
    assert snap["questions"] == 3
    assert snap["likes"] == 0
    assert set(COUNTERS) <= set(snap)


def test_active_counts_distinct_chats_and_first_tier_wins(analytics):
    analytics.active(1, paid=False)
    analytics.active(1, paid=True)  # upgrade later in the week must not reclassify
    analytics.active(2, paid=True)
    analytics.active(2, paid=True)
    analytics.active(None, paid=True)
    snap = analytics.snapshot(date(2026, 12, 14))
    assert (snap["active"], snap["free"], snap["paid"]) == (2, 1, 1)


def test_database_holds_no_chat_ids_or_text(analytics, tmp_path):
    analytics.active(215324216, paid=True)
    analytics.record("questions")
    analytics._db.commit()
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("a.sqlite3*"))
    assert b"215324216" not in raw


def test_same_chat_gets_unlinkable_tags_in_different_weeks(analytics, clock):
    analytics.active(7, paid=False)
    clock.now = _ts("2026-12-23")
    analytics.active(7, paid=False)
    digests = [r[0] for r in analytics._db.execute("SELECT digest FROM active_users")]
    assert len(digests) == 2 and digests[0] != digests[1]


def test_secret_is_private_and_reused(tmp_path, clock):
    first = WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)
    first.active(5, paid=False)
    first.close()
    assert (tmp_path / "a.key").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "a.sqlite3").stat().st_mode & 0o777 == 0o600
    second = WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)
    second.active(5, paid=False)  # same secret -> same tag -> still one user
    assert second.snapshot(date(2026, 12, 14))["active"] == 1
    second.close()


def test_bad_secret_length_is_rejected(tmp_path, clock):
    (tmp_path / "a.key").write_bytes(b"short")
    with pytest.raises(ValueError):
        WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)


def test_first_report_has_no_deltas(analytics):
    analytics.record("questions", 5)
    text = analytics.format_report(date(2026, 12, 14))
    assert "🧠" in text and "📊" not in text
    assert "Ответов запрошено: 5" in text
    assert "(+" not in text and "(-" not in text
    assert "Первая сводка" in text


def test_report_is_plain_text_without_markdown(analytics):
    text = analytics.format_report(date(2026, 12, 14))
    assert "*" not in text and "`" not in text and "_" not in text


def test_second_report_shows_week_over_week_deltas(analytics, clock):
    week1, week2 = date(2026, 12, 14), date(2026, 12, 21)
    analytics.record("questions", 10)
    analytics.record("likes", 3)
    analytics.record("dislikes", 1)
    analytics.active(1, paid=False)
    analytics.active(2, paid=True)
    analytics.commit_report(week1)
    clock.now = _ts("2026-12-23")
    analytics.record("questions", 7)
    analytics.record("likes", 5)
    analytics.active(1, paid=False)
    text = analytics.format_report(week2)
    assert "Ответов запрошено: 7 (-3)" in text
    assert "Лайков: 5 (+2)" in text
    assert "Дизлайков: 0 (-1)" in text
    assert "Активные: 1 (-1)" in text
    assert "Платные: 0 (-1)" in text
    assert "Первая сводка" not in text


def test_commit_erases_tags_and_old_counters_but_keeps_current_week(analytics, clock):
    week1 = date(2026, 12, 14)
    analytics.record("questions", 4)
    analytics.active(1, paid=False)
    clock.now = _ts("2026-12-22")
    analytics.record("questions", 2)  # next week already counting
    analytics.active(9, paid=False)
    analytics.commit_report(week1)
    assert analytics.has_report(week1)
    assert (
        analytics._db.execute(
            "SELECT COUNT(*) FROM active_users WHERE week = ?", ("2026-12-14",)
        ).fetchone()[0]
        == 0
    )
    assert analytics.snapshot(date(2026, 12, 21))["questions"] == 2
    assert analytics.snapshot(date(2026, 12, 21))["active"] == 1
    assert analytics._previous(date(2026, 12, 21))["questions"] == 4


def test_commit_is_idempotent_and_prunes_old_reports(analytics):
    week = date(2026, 12, 14)
    analytics.record("questions")
    analytics.commit_report(week)
    analytics.record("questions", 99)  # late event for an already-closed week
    analytics.commit_report(week)
    stored = analytics._db.execute(
        "SELECT snapshot FROM reports WHERE week = ?", ("2026-12-14",)
    ).fetchone()[0]
    assert '"questions":1' in stored
    analytics.commit_report(date(2027, 1, 18))
    assert not analytics.has_report(week)


def test_report_survives_reopen(tmp_path, clock):
    first = WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)
    first.record("questions", 3)
    first.commit_report(date(2026, 12, 14))
    first.close()
    clock.now = _ts("2026-12-23")
    second = WeeklyAnalytics(tmp_path / "a.sqlite3", tmp_path / "a.key", clock=clock)
    second.record("questions", 5)
    assert "(+2)" in second.format_report(date(2026, 12, 21))
    second.close()
    assert (
        sqlite3.connect(tmp_path / "a.sqlite3")
        .execute("SELECT COUNT(*) FROM reports")
        .fetchone()[0]
        == 1
    )
