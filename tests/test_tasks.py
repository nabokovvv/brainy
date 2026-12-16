"""Reminders: when a task is due, who may hold it, and that it is sent once."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from brainy_core.tasks import (
    ACCESS_PAUSE_KEEP_SECONDS,
    KIND_MONITOR,
    KIND_REMINDER,
    KIND_REQUEST,
    KIND_REQUEST_WEB,
    LIMITS,
    MAX_FAILS,
    MAX_LATE_SECONDS,
    MAX_TEXT_CHARS,
    PAUSE_ACCESS,
    PAUSE_BLOCKED,
    PAUSE_ERROR,
    PAUSE_USER,
    RETRY_SECONDS,
    STATUS_ACTIVE,
    STATUS_PAUSED,
    AsyncTaskStore,
    Schedule,
    ScheduleError,
    TaskBlocked,
    TaskGaveUp,
    TaskRunner,
    TaskStore,
    describe,
    next_run,
    parse_schedule,
    valid_timezone,
)

BERLIN = "Europe/Berlin"


def at(text: str, tz: str = BERLIN) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo(tz)).timestamp()


def local(moment: float, tz: str = BERLIN) -> str:
    return datetime.fromtimestamp(moment, ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M")


# Tuesday 2026-12-15, 14:35 in Berlin.
NOW = at("2026-12-15T14:35")


class NextRunTests(unittest.TestCase):
    def test_once_runs_at_its_moment_and_never_again(self) -> None:
        schedule = Schedule(repeat="once", at=NOW + 600)
        self.assertEqual(next_run(schedule, BERLIN, NOW), NOW + 600)
        self.assertIsNone(next_run(schedule, BERLIN, NOW + 600))

    def test_daily_is_today_if_still_ahead_else_tomorrow(self) -> None:
        self.assertEqual(
            local(next_run(Schedule(repeat="daily", hour=18, minute=0), BERLIN, NOW)),
            "2026-12-15 18:00",
        )
        self.assertEqual(
            local(next_run(Schedule(repeat="daily", hour=9, minute=0), BERLIN, NOW)),
            "2026-12-16 09:00",
        )

    def test_daily_at_the_exact_minute_moves_to_the_next_day(self) -> None:
        schedule = Schedule(repeat="daily", hour=14, minute=35)
        self.assertEqual(local(next_run(schedule, BERLIN, NOW)), "2026-12-16 14:35")

    def test_daily_keeps_its_local_hour_across_a_clock_change(self) -> None:
        # Berlin moves to summer time on 2027-03-28.
        schedule = Schedule(repeat="daily", hour=9, minute=0)
        before = next_run(schedule, BERLIN, at("2027-03-27T12:00"))
        after = next_run(schedule, BERLIN, before)
        self.assertEqual(local(before), "2027-03-28 09:00")
        self.assertEqual(local(after), "2027-03-29 09:00")
        self.assertEqual(after - before, 86_400.0)
        self.assertEqual(before - at("2027-03-27T09:00"), 23 * 3600.0)

    def test_weekly_picks_the_next_listed_day(self) -> None:
        schedule = Schedule(repeat="weekly", hour=7, minute=0, weekdays=(1, 5))
        first = next_run(schedule, BERLIN, NOW)
        second = next_run(schedule, BERLIN, first)
        self.assertEqual(local(first), "2026-12-18 07:00")  # Friday
        self.assertEqual(local(second), "2026-12-21 07:00")  # Monday

    def test_monthly_on_the_31st_uses_the_last_day_of_a_short_month(self) -> None:
        schedule = Schedule(repeat="monthly", hour=10, minute=0, day=31)
        runs = []
        moment = at("2027-01-15T00:00")
        for _ in range(3):
            moment = next_run(schedule, BERLIN, moment)
            runs.append(local(moment))
        self.assertEqual(runs, ["2027-01-31 10:00", "2027-02-28 10:00", "2027-03-31 10:00"])

    def test_interval_counts_from_the_planned_run_not_from_the_late_one(self) -> None:
        schedule = Schedule(repeat="interval", every_minutes=120)
        self.assertEqual(next_run(schedule, "", NOW), NOW + 7200)
        # Sent 90 s late: the next one is still two hours after the planned time.
        self.assertEqual(next_run(schedule, "", NOW + 90, anchor=NOW), NOW + 7200)

    def test_interval_after_a_long_outage_skips_to_the_future_on_the_same_grid(self) -> None:
        schedule = Schedule(repeat="interval", every_minutes=60)
        upcoming = next_run(schedule, "", NOW + 5 * 3600 + 10, anchor=NOW)
        self.assertEqual(upcoming, NOW + 6 * 3600)


class ParseScheduleTests(unittest.TestCase):
    def test_in_minutes_needs_no_time_zone(self) -> None:
        schedule = parse_schedule({"in_minutes": 20}, None, NOW)
        self.assertEqual((schedule.repeat, schedule.at), ("once", NOW + 1200))

    def test_a_clock_time_without_a_zone_is_refused_with_a_question(self) -> None:
        with self.assertRaises(ScheduleError) as raised:
            parse_schedule({"repeat": "daily", "time": "09:00"}, None, NOW)
        self.assertIn("time zone is not known", str(raised.exception))

    def test_a_bare_time_today_is_today_if_ahead_else_tomorrow(self) -> None:
        self.assertEqual(
            local(parse_schedule({"time": "18:00"}, BERLIN, NOW).at), "2026-12-15 18:00"
        )
        self.assertEqual(
            local(parse_schedule({"time": "09:00"}, BERLIN, NOW).at), "2026-12-16 09:00"
        )

    def test_tomorrow_and_an_explicit_date(self) -> None:
        tomorrow = parse_schedule({"time": "9:00", "days_from_today": 1}, BERLIN, NOW)
        dated = parse_schedule({"time": "09:30", "date": "2027-01-05"}, BERLIN, NOW)
        self.assertEqual(local(tomorrow.at), "2026-12-16 09:00")
        self.assertEqual(local(dated.at), "2027-01-05 09:30")

    def test_the_time_is_read_in_the_users_zone_not_the_servers(self) -> None:
        tokyo = parse_schedule({"time": "09:00", "days_from_today": 1}, "Asia/Tokyo", NOW)
        berlin = parse_schedule({"time": "09:00", "days_from_today": 1}, BERLIN, NOW)
        self.assertEqual(berlin.at - tokyo.at, 8 * 3600.0)

    def test_a_moment_that_already_passed_is_refused(self) -> None:
        for arguments in (
            {"time": "09:00", "days_from_today": 0},
            {"time": "09:00", "date": "2026-12-01"},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ScheduleError):
                parse_schedule(arguments, BERLIN, NOW)

    def test_bad_arguments_are_refused_not_guessed(self) -> None:
        cases = (
            {"repeat": "hourly"},
            {"time": "25:00"},
            {"time": "soon"},
            {"time": "09:00", "date": "2027-02-30"},
            {"time": "09:00", "date": "tomorrow"},
            {"in_minutes": 0},
            {"in_minutes": 60 * 24 * 400},
            {"repeat": "weekly", "time": "09:00"},
            {"repeat": "weekly", "time": "09:00", "weekdays": [0]},
            {"repeat": "weekly", "time": "09:00", "weekdays": [1, 8]},
            {"repeat": "weekly", "time": "09:00", "weekdays": "monday"},
            {"repeat": "monthly", "time": "09:00", "day_of_month": 32},
            {"repeat": "interval"},
            {"repeat": "interval", "interval_hours": 0},
            {"repeat": "interval", "interval_hours": 169},
            {"repeat": "interval", "interval_hours": True},
        )
        for arguments in cases:
            with self.subTest(arguments=arguments), self.assertRaises(ScheduleError):
                parse_schedule(arguments, BERLIN, NOW)

    def test_a_reminder_cannot_repeat_more_often_than_hourly(self) -> None:
        self.assertEqual(
            parse_schedule({"repeat": "interval", "interval_hours": 1}, None, NOW).every_minutes,
            60,
        )
        # "every 30 minutes" has no way in: in_minutes is for one-offs only.
        with self.assertRaises(ScheduleError):
            parse_schedule({"repeat": "interval", "in_minutes": 30}, None, NOW)

    def test_weekdays_are_sorted_and_deduplicated(self) -> None:
        schedule = parse_schedule(
            {"repeat": "weekly", "time": "07:00", "weekdays": [5, 1, "5"]}, BERLIN, NOW
        )
        self.assertEqual(schedule.weekdays, (1, 5))

    def test_a_schedule_survives_storage(self) -> None:
        schedule = Schedule(repeat="weekly", hour=7, minute=5, weekdays=(1, 5))
        self.assertEqual(Schedule.from_json(schedule.to_json()), schedule)


class TimezoneTests(unittest.TestCase):
    def test_only_real_zone_names_pass(self) -> None:
        self.assertEqual(valid_timezone(" Europe/Berlin "), "Europe/Berlin")
        self.assertEqual(
            valid_timezone("America/Argentina/Buenos_Aires"), "America/Argentina/Buenos_Aires"
        )
        for bad in (
            "",
            None,
            3,
            "Berlin",
            "Europe/Atlantis",
            "../etc/passwd",
            "/etc/localtime",
            "Europe/Berlin/../../x",
            "x" * 80,
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(valid_timezone(bad))


def _phrase(key: str, **values: object) -> str:
    if key == "task_weekdays":
        return "Mon, Tue, Wed, Thu, Fri, Sat, Sun"
    return key + "".join(f" {name}={value}" for name, value in sorted(values.items()))


class DescribeTests(unittest.TestCase):
    def test_each_kind_of_schedule_is_put_in_words(self) -> None:
        cases = {
            "2026-12-16 09:00 (Europe/Berlin)": Schedule(repeat="once", at=at("2026-12-16T09:00")),
            "task_when_daily time=09:05 (Europe/Berlin)": Schedule(
                repeat="daily", hour=9, minute=5
            ),
            "task_when_weekly days=Mon, Fri time=07:00 (Europe/Berlin)": Schedule(
                repeat="weekly", hour=7, weekdays=(1, 5)
            ),
            "task_when_monthly day=31 time=10:00 (Europe/Berlin)": Schedule(
                repeat="monthly", hour=10, day=31
            ),
            "task_when_interval hours=2": Schedule(repeat="interval", every_minutes=120),
        }
        for expected, schedule in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(describe(schedule, BERLIN, _phrase, now=NOW), expected)

    def test_a_one_off_without_a_zone_is_shown_as_time_left_not_as_utc(self) -> None:
        soon = Schedule(repeat="once", at=NOW + 20 * 60)
        later = Schedule(repeat="once", at=NOW + 150 * 60)
        self.assertEqual(describe(soon, "", _phrase, now=NOW), "task_when_in_minutes minutes=20")
        self.assertEqual(
            describe(later, "", _phrase, now=NOW), "task_when_in_hours hours=2 minutes=30"
        )


class _StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = f"{self.tmp.name}/tasks.sqlite3"
        self.store = TaskStore(self.path)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.store.close)

    def add(
        self,
        chat_id: int = 1,
        schedule: Schedule | None = None,
        *,
        now: float = NOW,
        text: str = "позвонить в банк",
    ):
        return self.store.add(
            chat_id,
            KIND_REMINDER,
            text,
            schedule or Schedule(repeat="daily", hour=9, minute=0),
            BERLIN,
            "ru",
            now=now,
        )


class TaskStoreTests(_StoreCase):
    def test_a_task_is_stored_with_its_first_run(self) -> None:
        task = self.add()
        self.assertEqual(task.text, "позвонить в банк")
        self.assertEqual(local(task.next_run), "2026-12-16 09:00")
        self.assertEqual((task.status, task.lang, task.tz), (STATUS_ACTIVE, "ru", BERLIN))
        self.assertEqual([t.id for t in self.store.list(1)], [task.id])

    def test_the_text_is_capped(self) -> None:
        self.assertEqual(len(self.add(text="я" * 5000).text), MAX_TEXT_CHARS)

    def test_a_one_off_in_the_past_is_not_stored(self) -> None:
        self.assertIsNone(self.add(schedule=Schedule(repeat="once", at=NOW - 1)))
        self.assertEqual(self.store.list(1), [])

    def test_the_limit_is_per_chat_and_counts_paused_tasks(self) -> None:
        limit = LIMITS[KIND_REMINDER]
        tasks = [self.add() for _ in range(limit)]
        self.assertTrue(all(tasks))
        self.assertIsNone(self.add())
        self.store.pause(1, tasks[0].id, PAUSE_USER, now=NOW)
        self.assertIsNone(self.add())
        self.assertIsNotNone(self.add(chat_id=2))
        self.store.delete(1, tasks[0].id)
        self.assertIsNotNone(self.add())

    def test_the_limit_holds_when_two_requests_race(self) -> None:
        for _ in range(LIMITS[KIND_REMINDER] - 1):
            self.add()
        barrier = threading.Barrier(12)
        results: list[object] = []

        def worker() -> None:
            store = TaskStore(self.path)
            try:
                barrier.wait()
                results.append(
                    store.add(
                        1,
                        KIND_REMINDER,
                        "x",
                        Schedule(repeat="daily", hour=9),
                        BERLIN,
                        "ru",
                        now=NOW,
                    )
                )
            finally:
                store.close()

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(self.store.count(1, KIND_REMINDER), LIMITS[KIND_REMINDER])

    def test_another_chat_cannot_touch_a_task(self) -> None:
        task = self.add(chat_id=1)
        self.assertFalse(self.store.pause(2, task.id, PAUSE_USER, now=NOW))
        self.assertFalse(self.store.delete(2, task.id))
        self.assertFalse(self.store.resume(2, task.id, now=NOW))
        self.assertEqual(self.store.get(task.id).status, STATUS_ACTIVE)
        self.assertEqual(self.store.list(2), [])

    def test_a_paused_task_is_not_due_and_resumes_at_a_future_time(self) -> None:
        task = self.add()
        self.store.pause(1, task.id, PAUSE_USER, now=NOW)
        week_later = NOW + 7 * 86_400
        self.assertEqual(self.store.due(week_later), [])
        self.assertTrue(self.store.resume(1, task.id, now=week_later))
        resumed = self.store.get(task.id)
        self.assertEqual(resumed.status, STATUS_ACTIVE)
        self.assertEqual(local(resumed.next_run), "2026-12-23 09:00")
        self.assertEqual(self.store.due(week_later), [])

    def test_resuming_a_one_off_whose_time_passed_removes_it(self) -> None:
        task = self.add(schedule=Schedule(repeat="once", at=NOW + 60))
        self.store.pause(1, task.id, PAUSE_USER, now=NOW)
        self.assertFalse(self.store.resume(1, task.id, now=NOW + 3600))
        self.assertIsNone(self.store.get(task.id))

    def test_claim_moves_a_repeating_task_on_and_can_be_won_once(self) -> None:
        task = self.add()
        moment = task.next_run + 5
        self.assertEqual([t.id for t in self.store.due(moment)], [task.id])
        self.assertTrue(self.store.claim(task, now=moment))
        self.assertFalse(self.store.claim(task, now=moment))
        self.assertEqual(self.store.due(moment), [])
        self.assertEqual(local(self.store.get(task.id).next_run), "2026-12-17 09:00")

    def test_a_one_off_is_gone_once_delivered_and_never_due_twice(self) -> None:
        task = self.add(schedule=Schedule(repeat="once", at=NOW + 60))
        self.assertTrue(self.store.claim(task, now=NOW + 61))
        self.assertEqual(self.store.due(NOW + 3600), [])
        self.assertEqual(self.store.list(1), [])
        self.assertEqual(self.store.count(1, KIND_REMINDER), 0)
        self.store.delivered(task.id)
        self.assertIsNone(self.store.get(task.id))

    def test_a_failed_send_comes_back_then_pauses_after_three(self) -> None:
        task = self.add(schedule=Schedule(repeat="once", at=NOW + 60))
        self.store.claim(task, now=NOW + 61)
        self.assertEqual(self.store.retry(task.id, at=NOW + 400, now=NOW + 61), 1)
        again = self.store.get(task.id)
        self.assertEqual((again.status, again.next_run), (STATUS_ACTIVE, NOW + 400))
        self.assertEqual(self.store.retry(task.id, at=NOW + 800, now=NOW + 400), 2)
        self.assertEqual(self.store.retry(task.id, at=NOW + 1200, now=NOW + 800), MAX_FAILS)
        paused = self.store.get(task.id)
        self.assertEqual((paused.status, paused.pause_reason), (STATUS_PAUSED, PAUSE_ERROR))

    def test_a_delivery_clears_the_failure_count(self) -> None:
        task = self.add()
        self.store.retry(task.id, at=NOW, now=NOW)
        self.store.delivered(task.id)
        self.assertEqual(self.store.get(task.id).fails, 0)

    def test_tasks_paused_for_access_are_kept_thirty_days_then_dropped(self) -> None:
        task = self.add()
        mine = self.add(chat_id=2)
        self.store.pause_chat(1, PAUSE_ACCESS, now=NOW)
        self.store.pause(2, mine.id, PAUSE_USER, now=NOW)
        self.assertEqual(self.store.purge(now=NOW + ACCESS_PAUSE_KEEP_SECONDS - 60), 0)
        self.assertIsNotNone(self.store.get(task.id))
        self.assertEqual(self.store.purge(now=NOW + ACCESS_PAUSE_KEEP_SECONDS + 60), 1)
        self.assertIsNone(self.store.get(task.id))
        # A pause the user chose is theirs to keep.
        self.assertIsNotNone(self.store.get(mine.id))

    def test_a_new_code_resumes_only_what_the_access_paused(self) -> None:
        by_access = self.add()
        by_user = self.add()
        self.store.pause(1, by_user.id, PAUSE_USER, now=NOW)
        self.store.pause_chat(1, PAUSE_ACCESS, now=NOW)
        self.assertEqual(self.store.paused_chats(PAUSE_ACCESS), [1])
        self.assertEqual(self.store.resume_chat(1, PAUSE_ACCESS, now=NOW + 86_400), 1)
        self.assertEqual(self.store.get(by_access.id).status, STATUS_ACTIVE)
        self.assertEqual(self.store.get(by_user.id).status, STATUS_PAUSED)

    def test_the_time_zone_is_kept_per_chat(self) -> None:
        self.assertEqual(self.store.get_tz(1), "")
        self.store.set_tz(1, BERLIN, now=NOW)
        self.store.set_tz(1, "Asia/Tokyo", now=NOW)
        self.assertEqual(self.store.get_tz(1), "Asia/Tokyo")
        self.assertEqual(self.store.get_tz(2), "")

    def test_tasks_survive_a_restart(self) -> None:
        task = self.add()
        self.store.close()
        self.store = TaskStore(self.path)
        self.assertEqual(self.store.get(task.id).text, "позвонить в банк")

    def test_the_file_holds_nothing_but_tasks_zones_and_run_times(self) -> None:
        conn = sqlite3.connect(self.path)
        try:
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                if not row[0].startswith("sqlite_")
            }
        finally:
            conn.close()
        self.assertEqual(tables, {"tasks", "task_prefs", "task_runs", "task_pages"})
        # The run log holds no text: chat, kind and a time.
        conn = sqlite3.connect(self.path)
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(task_runs)")}
        finally:
            conn.close()
        self.assertEqual(columns, {"chat_id", "kind", "at"})


class TaskRunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = TaskStore(f"{self.tmp.name}/tasks.sqlite3")
        self.store = AsyncTaskStore(self.raw)
        self.now = NOW
        self.sent: list[int] = []
        self.paid: set[int] = {1, 2, 3}
        self.failures: list[Exception] = []
        self.notices: list[int] = []
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.raw.close)

    def add(self, chat_id: int = 1, schedule: Schedule | None = None):
        return self.raw.add(
            chat_id,
            KIND_REMINDER,
            "вода",
            schedule or Schedule(repeat="once", at=self.now + 60),
            BERLIN,
            "ru",
            now=self.now,
        )

    def runner(self, **kwargs) -> TaskRunner:
        async def send(task) -> None:
            if self.failures:
                raise self.failures.pop(0)
            self.sent.append(task.id)

        async def has_access(chat_id: int) -> bool:
            return chat_id in self.paid

        async def on_paused(task) -> None:
            self.notices.append(task.id)

        return TaskRunner(
            self.store,
            send=send,
            has_access=has_access,
            on_paused=on_paused,
            clock=lambda: self.now,
            **kwargs,
        )

    async def test_nothing_is_sent_before_its_time_and_once_after(self) -> None:
        task = self.add()
        runner = self.runner()
        self.assertEqual(await runner.tick(), 0)
        self.now += 61
        self.assertEqual(await runner.tick(), 1)
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(self.sent, [task.id])
        self.assertIsNone(self.raw.get(task.id))

    async def test_a_repeating_task_is_sent_once_per_day(self) -> None:
        task = self.add(schedule=Schedule(repeat="daily", hour=9, minute=0))
        runner = self.runner()
        for _ in range(3):
            self.now = self.raw.get(task.id).next_run + 1
            await runner.tick()
            await runner.tick()
        self.assertEqual(self.sent, [task.id] * 3)

    async def test_tasks_due_together_go_out_one_at_a_time_in_order(self) -> None:
        tasks = [self.add(chat_id=1 + index % 3) for index in range(6)]
        active = 0
        peak = 0
        order: list[int] = []

        async def send(task) -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await __import__("asyncio").sleep(0)
            order.append(task.id)
            active -= 1

        async def has_access(chat_id: int) -> bool:
            return True

        runner = TaskRunner(self.store, send=send, has_access=has_access, clock=lambda: self.now)
        self.now += 61
        import asyncio

        counts = await asyncio.gather(runner.tick(), runner.tick(), runner.tick())
        self.assertEqual(sorted(counts), [0, 0, 6])
        self.assertEqual(peak, 1)
        self.assertEqual(order, [task.id for task in tasks])

    async def test_a_chat_without_access_gets_nothing_and_its_tasks_wait(self) -> None:
        task = self.add(chat_id=1)
        other = self.add(chat_id=2)
        self.paid.discard(1)
        runner = self.runner()
        self.now += 61
        await runner.tick()
        self.assertEqual(self.sent, [other.id])
        paused = self.raw.get(task.id)
        self.assertEqual((paused.status, paused.pause_reason), (STATUS_PAUSED, PAUSE_ACCESS))

    async def test_access_coming_back_resumes_the_tasks(self) -> None:
        task = self.add(chat_id=1, schedule=Schedule(repeat="daily", hour=9, minute=0))
        self.paid.discard(1)
        runner = self.runner()
        self.now = task.next_run + 1
        await runner.tick()
        self.paid.add(1)
        self.now += 3600
        await runner.tick()
        resumed = self.raw.get(task.id)
        self.assertEqual(resumed.status, STATUS_ACTIVE)
        self.assertGreater(resumed.next_run, self.now)
        self.assertEqual(self.sent, [])

    async def test_a_broken_access_check_neither_sends_nor_pauses(self) -> None:
        task = self.add()

        async def send(task) -> None:
            self.sent.append(task.id)

        async def has_access(chat_id: int) -> bool:
            raise RuntimeError("store down")

        runner = TaskRunner(self.store, send=send, has_access=has_access, clock=lambda: self.now)
        self.now += 61
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.get(task.id).status, STATUS_ACTIVE)

    async def test_a_chat_that_blocked_the_bot_has_all_its_tasks_paused(self) -> None:
        first = self.add(chat_id=1)
        second = self.add(chat_id=1, schedule=Schedule(repeat="daily", hour=9, minute=0))
        self.failures.append(TaskBlocked())
        runner = self.runner()
        self.now += 61
        await runner.tick()
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.get(second.id).pause_reason, PAUSE_BLOCKED)
        self.assertEqual(self.raw.list(1)[0].id, second.id)
        self.assertNotEqual(
            self.raw.get(first.id).status if self.raw.get(first.id) else "", STATUS_ACTIVE
        )

    async def test_a_send_that_fails_is_retried_and_then_delivered(self) -> None:
        task = self.add()
        self.failures.append(RuntimeError("network"))
        runner = self.runner()
        self.now += 61
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(await runner.tick(), 0)  # not before the retry delay
        self.now += RETRY_SECONDS + 1
        self.assertEqual(await runner.tick(), 1)
        self.assertEqual(self.sent, [task.id])
        self.assertEqual(self.notices, [])

    async def test_three_failures_pause_the_task_and_tell_the_user_once(self) -> None:
        task = self.add()
        self.failures.extend(RuntimeError("network") for _ in range(MAX_FAILS))
        runner = self.runner()
        self.now += 61
        for _ in range(MAX_FAILS + 2):
            await runner.tick()
            self.now += RETRY_SECONDS + 1
        self.assertEqual(self.sent, [])
        self.assertEqual(self.notices, [task.id])
        self.assertEqual(self.raw.get(task.id).pause_reason, PAUSE_ERROR)

    async def test_a_repeating_task_found_hours_late_is_skipped_not_sent(self) -> None:
        task = self.add(schedule=Schedule(repeat="daily", hour=9, minute=0))
        due = task.next_run
        runner = self.runner()
        self.now = due + MAX_LATE_SECONDS + 60
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(self.sent, [])
        moved = self.raw.get(task.id)
        self.assertEqual(moved.status, STATUS_ACTIVE)
        self.assertEqual(moved.next_run, due + 86_400)

    async def test_a_repeating_task_a_little_late_is_still_sent(self) -> None:
        task = self.add(schedule=Schedule(repeat="daily", hour=9, minute=0))
        runner = self.runner()
        self.now = task.next_run + MAX_LATE_SECONDS - 60
        self.assertEqual(await runner.tick(), 1)

    async def test_a_one_off_is_sent_however_late(self) -> None:
        task = self.add()
        runner = self.runner()
        self.now += 2 * 86_400
        self.assertEqual(await runner.tick(), 1)
        self.assertEqual(self.sent, [task.id])

    async def test_one_tick_sends_at_most_its_batch(self) -> None:
        for index in range(5):
            self.add(chat_id=1 + index % 3)
        runner = self.runner(batch=2)
        self.now += 61
        self.assertEqual(await runner.tick(), 2)
        self.assertEqual(await runner.tick(), 2)
        self.assertEqual(await runner.tick(), 1)


if __name__ == "__main__":
    unittest.main()


class ScheduledRequestRunTests(unittest.IsolatedAsyncioTestCase):
    """Generated kinds: the daily run allowance, counted per chat, not per task."""

    def setUp(self) -> None:
        from brainy_core.tasks import KIND_REQUEST, KIND_REQUEST_WEB

        self.REQUEST, self.WEB = KIND_REQUEST, KIND_REQUEST_WEB
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = TaskStore(f"{self.tmp.name}/tasks.sqlite3")
        self.store = AsyncTaskStore(self.raw)
        self.now = NOW
        self.sent: list[int] = []
        self.skipped: list[int] = []
        self.failures: list[Exception] = []
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.raw.close)

    def add(self, kind: str, chat_id: int = 1, hour: int = 7):
        return self.raw.add(
            chat_id,
            kind,
            "сводка новостей о крипте",
            Schedule(repeat="daily", hour=hour, minute=0),
            BERLIN,
            "ru",
            now=self.now,
        )

    def due(self, task) -> None:
        self.raw._conn.execute(
            "UPDATE tasks SET next_run = ? WHERE id = ?", (self.now - 1, task.id)
        )

    def runner(self, **kwargs) -> TaskRunner:
        from brainy_core.tasks import KINDS_GENERATED

        async def send(task) -> None:
            if self.failures:
                raise self.failures.pop(0)
            self.sent.append(task.id)

        async def has_access(chat_id: int) -> bool:
            return True

        async def on_skipped(task) -> None:
            self.skipped.append(task.id)

        return TaskRunner(
            self.store,
            send=send,
            has_access=has_access,
            on_skipped=on_skipped,
            clock=lambda: self.now,
            kinds=kwargs.pop("kinds", KINDS_GENERATED),
            **kwargs,
        )

    def test_limits_are_one_with_web_and_two_without(self) -> None:
        from brainy_core.tasks import DAILY_RUNS, LIMITS

        self.assertEqual((LIMITS[self.WEB], LIMITS[self.REQUEST]), (1, 2))
        self.assertEqual((DAILY_RUNS[self.WEB], DAILY_RUNS[self.REQUEST]), (1, 2))
        self.assertIsNotNone(self.add(self.WEB))
        self.assertIsNone(self.add(self.WEB))
        self.assertIsNotNone(self.add(self.REQUEST))
        self.assertIsNotNone(self.add(self.REQUEST))
        self.assertIsNone(self.add(self.REQUEST))
        # Reminders have their own ten.
        self.assertIsNotNone(self.add("reminder"))

    async def test_a_daily_request_runs_every_day(self) -> None:
        task = self.add(self.WEB)
        runner = self.runner()
        for _ in range(3):
            self.now = self.raw.get(task.id).next_run + 1
            await runner.tick()
            await runner.tick()
        self.assertEqual(self.sent, [task.id] * 3)
        self.assertEqual(self.skipped, [])

    async def test_deleting_and_setting_again_does_not_buy_a_second_run(self) -> None:
        first = self.add(self.WEB)
        self.due(first)
        runner = self.runner()
        self.assertEqual(await runner.tick(), 1)
        self.raw.delete(1, first.id)
        second = self.add(self.WEB)
        self.due(second)
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(self.sent, [first.id])
        self.assertEqual(self.skipped, [second.id])
        # The skipped task stays and comes back at its next time.
        self.assertGreater(self.raw.get(second.id).next_run, self.now)

    async def test_two_requests_without_web_run_the_same_day_a_third_kind_is_separate(
        self,
    ) -> None:
        a, b, web = self.add(self.REQUEST), self.add(self.REQUEST), self.add(self.WEB)
        for task in (a, b, web):
            self.due(task)
        self.assertEqual(await self.runner().tick(), 3)
        self.assertEqual(sorted(self.sent), sorted([a.id, b.id, web.id]))

    async def test_the_allowance_is_per_chat(self) -> None:
        mine, theirs = self.add(self.WEB, chat_id=1), self.add(self.WEB, chat_id=2)
        self.due(mine)
        self.due(theirs)
        self.assertEqual(await self.runner().tick(), 2)

    async def test_the_window_frees_up_after_twenty_hours(self) -> None:
        from brainy_core.tasks import RUN_WINDOW_SECONDS

        self.assertTrue(self.raw.start_run(1, self.WEB, now=self.now))
        self.assertFalse(self.raw.start_run(1, self.WEB, now=self.now + RUN_WINDOW_SECONDS - 60))
        self.assertTrue(self.raw.start_run(1, self.WEB, now=self.now + RUN_WINDOW_SECONDS + 1))

    def test_a_run_holds_the_allowance_for_most_of_a_day_not_a_whole_one(self) -> None:
        # Fixed numbers on purpose: hours later the run still counts, and the
        # next morning's run (a little under 24 h later when the last one was
        # late) is allowed.
        self.assertTrue(self.raw.start_run(1, self.WEB, now=self.now))
        self.assertFalse(self.raw.start_run(1, self.WEB, now=self.now + 3 * 3600))
        self.assertFalse(self.raw.start_run(1, self.WEB, now=self.now + 12 * 3600))
        self.assertTrue(self.raw.start_run(1, self.WEB, now=self.now + 23 * 3600))

    async def test_a_retry_is_the_same_run_not_a_new_one(self) -> None:
        task = self.add(self.WEB)
        self.due(task)
        self.failures.append(RuntimeError("provider down"))
        runner = self.runner()
        self.assertEqual(await runner.tick(), 0)
        self.assertEqual(self.raw.get(task.id).fails, 1)
        self.now = self.raw.get(task.id).next_run + 1
        self.assertEqual(await runner.tick(), 1)
        self.assertEqual(self.sent, [task.id])
        self.assertEqual(self.skipped, [])

    async def test_failing_three_times_pauses_and_uses_one_run(self) -> None:
        from brainy_core.tasks import MAX_FAILS

        task = self.add(self.WEB)
        self.due(task)
        runner = self.runner()
        for _ in range(MAX_FAILS):
            self.failures.append(RuntimeError("provider down"))
            await runner.tick()
            self.now = (self.raw.get(task.id).next_run or self.now) + 1
        self.assertEqual(self.raw.get(task.id).status, "paused")
        used = self.raw._conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0]
        self.assertEqual(used, 1)

    async def test_a_reminder_runner_never_takes_a_request_and_back(self) -> None:
        from brainy_core.tasks import KIND_REMINDER

        request = self.add(self.REQUEST)
        reminder = self.add(KIND_REMINDER)
        self.due(request)
        self.due(reminder)
        self.assertEqual(await self.runner(kinds=(KIND_REMINDER,)).tick(), 1)
        self.assertEqual(self.sent, [reminder.id])
        self.assertEqual(await self.runner().tick(), 1)
        self.assertEqual(self.sent, [reminder.id, request.id])

    async def test_reminders_never_touch_the_run_log(self) -> None:
        from brainy_core.tasks import KIND_REMINDER

        for _ in range(5):
            self.due(self.add(KIND_REMINDER))
        await self.runner(kinds=(KIND_REMINDER,)).tick()
        self.assertEqual(len(self.sent), 5)
        self.assertEqual(self.raw._conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0], 0)

    async def test_the_run_log_is_purged_after_the_window(self) -> None:
        from brainy_core.tasks import RUN_WINDOW_SECONDS

        self.raw.start_run(1, self.WEB, now=self.now)
        self.raw.purge(now=self.now + RUN_WINDOW_SECONDS + 1)
        self.assertEqual(self.raw._conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0], 0)

    async def test_a_blocked_chat_on_the_skip_notice_pauses_everything(self) -> None:
        from brainy_core.tasks import TaskBlocked

        task = self.add(self.WEB)
        self.raw.start_run(1, self.WEB, now=self.now)
        self.due(task)

        async def blocked(task) -> None:
            raise TaskBlocked

        async def send(task) -> None:
            self.sent.append(task.id)

        async def ok(chat_id: int) -> bool:
            return True

        runner = TaskRunner(
            self.store, send=send, has_access=ok, on_skipped=blocked, clock=lambda: self.now
        )
        await runner.tick()
        self.assertEqual(self.raw.get(task.id).pause_reason, "blocked")


class PageWatchStoreTests(_StoreCase):
    """Monitors: one shared allowance with requests, the page kept exactly as long as its task."""

    def watch(self, chat_id: int = 1, page: str | None = "Цена: 100", *, now: float = NOW):
        return self.store.add(
            chat_id,
            KIND_MONITOR,
            "цена",
            Schedule(repeat="daily", hour=9, minute=0),
            BERLIN,
            "ru",
            now=now,
            url="https://shop.example.com/x",
            page=page,
        )

    def request(self, chat_id: int = 1):
        return self.store.add(
            chat_id,
            KIND_REQUEST,
            "слово дня",
            Schedule(repeat="daily", hour=8, minute=0),
            BERLIN,
            "ru",
            now=NOW,
        )

    def test_the_first_reading_is_stored_with_the_task(self) -> None:
        task = self.watch()
        self.assertEqual(task.url, "https://shop.example.com/x")
        self.assertEqual(self.store.get(task.id).url, "https://shop.example.com/x")
        page = self.store.page(task.id)
        self.assertEqual((page.text, page.fails), ("Цена: 100", 0))
        self.assertEqual(len(page.hash), 64)

    def test_monitors_and_requests_share_two_places(self) -> None:
        self.assertIsNotNone(self.request())
        self.assertIsNotNone(self.watch())
        self.assertIsNone(self.watch())
        self.assertIsNone(self.request())
        self.assertEqual(self.store.count(1, KIND_MONITOR), 2)
        self.assertEqual(self.store.count(1, KIND_REQUEST), 2)
        # Other chats and other groups are untouched.
        self.assertIsNotNone(self.watch(chat_id=2))
        self.assertIsNotNone(
            self.store.add(
                1,
                KIND_REQUEST_WEB,
                "новости",
                Schedule(repeat="daily", hour=8, minute=0),
                BERLIN,
                "ru",
                now=NOW,
            )
        )

    def test_a_refused_watch_leaves_no_page(self) -> None:
        self.request()
        self.watch()
        self.assertIsNone(self.watch(page="другая"))
        conn = sqlite3.connect(self.path)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM task_pages").fetchone()[0], 1)
        finally:
            conn.close()

    def test_monitors_and_requests_share_the_daily_runs(self) -> None:
        self.assertTrue(self.store.start_run(1, KIND_REQUEST, now=NOW))
        self.assertTrue(self.store.start_run(1, KIND_MONITOR, now=NOW + 1))
        self.assertFalse(self.store.start_run(1, KIND_MONITOR, now=NOW + 2))
        self.assertFalse(self.store.start_run(1, KIND_REQUEST, now=NOW + 3))
        self.assertTrue(self.store.start_run(1, KIND_REQUEST_WEB, now=NOW + 4))

    def test_save_page_replaces_the_baseline_and_resets_failures(self) -> None:
        task = self.watch()
        self.assertEqual(self.store.page_failed(task.id, now=NOW), 1)
        self.assertEqual(self.store.page_failed(task.id, now=NOW), 2)
        self.store.save_page(task.id, "Цена: 90", now=NOW)
        page = self.store.page(task.id)
        self.assertEqual((page.text, page.fails), ("Цена: 90", 0))

    def test_turning_a_watch_back_on_resets_its_failures(self) -> None:
        task = self.watch()
        for _ in range(3):
            self.store.page_failed(task.id, now=NOW)
        self.store.pause(1, task.id, PAUSE_ERROR, now=NOW)
        self.assertTrue(self.store.resume(1, task.id, now=NOW + 60))
        self.assertEqual(self.store.page(task.id).fails, 0)

    def test_deleting_the_task_deletes_its_page(self) -> None:
        task = self.watch()
        self.assertFalse(self.store.delete(2, task.id))
        self.assertIsNotNone(self.store.page(task.id))
        self.assertTrue(self.store.delete(1, task.id))
        self.assertIsNone(self.store.page(task.id))

    def test_purged_tasks_take_their_pages(self) -> None:
        task = self.watch()
        self.store.pause_chat(1, PAUSE_ACCESS, now=NOW)
        self.assertEqual(self.store.purge(now=NOW + ACCESS_PAUSE_KEEP_SECONDS + 1), 1)
        self.assertIsNone(self.store.page(task.id))

    def test_a_file_from_an_older_release_gains_the_url_column(self) -> None:
        self.store.close()
        conn = sqlite3.connect(self.path)
        try:
            conn.execute("DROP TABLE tasks")
            conn.execute(
                "CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, "
                "kind TEXT NOT NULL, text TEXT NOT NULL, schedule TEXT NOT NULL, tz TEXT NOT NULL, "
                "lang TEXT NOT NULL, next_run REAL, status TEXT NOT NULL DEFAULT 'active', "
                "pause_reason TEXT NOT NULL DEFAULT '', paused_at REAL, fails INTEGER NOT NULL "
                "DEFAULT 0, last_run REAL, created_at REAL NOT NULL)"
            )
            conn.execute(
                "INSERT INTO tasks (chat_id, kind, text, schedule, tz, lang, next_run, created_at) "
                "VALUES (1, 'reminder', 'старая', ?, 'UTC', 'ru', ?, ?)",
                (Schedule(repeat="daily", hour=9, minute=0).to_json(), NOW + 60, NOW),
            )
            conn.commit()
        finally:
            conn.close()
        self.store = TaskStore(self.path)
        (old,) = self.store.list(1)
        self.assertEqual((old.text, old.url), ("старая", ""))
        self.assertIsNotNone(self.watch())


class GaveUpRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_task_that_gave_up_is_paused_without_a_retry(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = AsyncTaskStore(TaskStore(f"{tmp.name}/t.sqlite3"))
        self.addCleanup(store.close)
        task = await store.call(
            "add",
            1,
            KIND_MONITOR,
            "цена",
            Schedule(repeat="daily", hour=14, minute=0),
            BERLIN,
            "ru",
            now=NOW - 3600,
            url="https://e.example.com/",
            page="x",
        )
        sent: list = []

        async def send(t):
            sent.append(t.id)
            raise TaskGaveUp

        async def allowed(_chat: int) -> bool:
            return True

        runner = TaskRunner(store, send=send, has_access=allowed, clock=lambda: NOW)
        await runner.tick()
        self.assertEqual(sent, [task.id])
        after = await store.call("get", task.id)
        self.assertEqual((after.status, after.pause_reason), ("paused", PAUSE_ERROR))
        await runner.tick()
        self.assertEqual(sent, [task.id])
