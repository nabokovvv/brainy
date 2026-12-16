"""The weekly aggregates are counted where the outcome is known, and reported once."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import bot
import config
from brainy_core.providers.searxng import (
    SearchCache,
    SearxngFirstProvider,
    SearxngSearchProvider,
)
from brainy_core.providers.web_search import SearchUnavailableError
from brainy_core.search import SearchQuery, SearchResult
from brainy_core.weekly_analytics import WeeklyAnalytics
from localization import Translator

WEEK = date(2026, 12, 14)


def _ts(day: str) -> float:
    return datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


def _payload(count: int) -> dict:
    return {
        "results": [
            {"title": f"T{i}", "url": f"https://s{i}.example/", "content": "c", "engines": ["bing"]}
            for i in range(count)
        ],
        "infoboxes": [],
    }


def _client(payload: dict | None) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if payload is None:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class _Paid:
    name = "paid"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def search(self, request: SearchQuery):
        if self.error:
            raise self.error
        return tuple(
            SearchResult(f"P{i}", f"https://p{i}.example", "p", i + 1, "tavily") for i in range(4)
        )


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.now = _ts("2026-12-16")
        self.analytics = WeeklyAnalytics(
            Path(self.dir.name) / "a.sqlite3", Path(self.dir.name) / "a.key", clock=lambda: self.now
        )
        self.addCleanup(self.analytics.close)
        patcher = patch.object(bot, "_weekly_analytics", self.analytics)
        patcher.start()
        self.addCleanup(patcher.stop)

    def snap(self) -> dict[str, int]:
        return self.analytics.snapshot(WEEK)


class SearchCountingTests(_Base, unittest.IsolatedAsyncioTestCase):
    async def _provider(self, payload, fallback, cache=None):
        client = _client(payload)
        self.addAsyncCleanup(client.aclose)
        return SearxngFirstProvider(
            SearxngSearchProvider(client, "http://pi:8888"),
            fallback,
            cache=cache,
            on_event=bot._count,
        )

    async def test_own_results_are_counted_as_searxng_only(self) -> None:
        provider = await self._provider(_payload(5), _Paid())
        await provider.search(SearchQuery("q", "en"))
        snap = self.snap()
        self.assertEqual((snap["search_searxng"], snap["search_paid_fallback"]), (1, 0))

    async def test_too_few_results_count_the_paid_call(self) -> None:
        provider = await self._provider(_payload(1), _Paid())
        await provider.search(SearchQuery("q", "en"))
        snap = self.snap()
        self.assertEqual((snap["search_searxng"], snap["search_paid_fallback"]), (0, 1))

    async def test_paid_call_is_counted_even_when_it_fails_and_own_results_win(self) -> None:
        provider = await self._provider(_payload(2), _Paid(SearchUnavailableError("quota")))
        await provider.search(SearchQuery("q", "en"))
        snap = self.snap()
        self.assertEqual((snap["search_searxng"], snap["search_paid_fallback"]), (1, 1))
        self.assertEqual(snap["search_errors"], 0)

    async def test_cache_hit_is_counted_and_costs_no_upstream_call(self) -> None:
        provider = await self._provider(_payload(5), _Paid(), cache=SearchCache(3600))
        await provider.search(SearchQuery("Курс  доллара", "ru"))
        await provider.search(SearchQuery("курс доллара", "ru"))
        snap = self.snap()
        self.assertEqual((snap["search_searxng"], snap["search_cache"]), (1, 1))

    async def test_total_failure_counts_one_search_error(self) -> None:
        provider = await self._provider(None, _Paid(SearchUnavailableError("quota")))
        with self.assertRaises(SearchUnavailableError):
            await provider.search(SearchQuery("q", "en"))
        self.assertEqual(self.snap()["search_errors"], 1)

    async def test_a_broken_counter_never_breaks_a_search(self) -> None:
        client = _client(_payload(5))
        self.addAsyncCleanup(client.aclose)

        def boom(_: str) -> None:
            raise RuntimeError("disk full")

        provider = SearxngFirstProvider(
            SearxngSearchProvider(client, "http://pi:8888"), _Paid(), on_event=boom
        )
        self.assertEqual(len(await provider.search(SearchQuery("q", "en"))), 5)


class CounterHelperTests(_Base):
    def test_failure_replies_count_as_question_errors_only_for_spike_keys(self) -> None:
        translator = Translator(str(Path(__file__).parent.parent / "translations.json"))
        for key in ("error_generic", "error_timeout", "web_unavailable"):
            bot._failure_text(translator, key, "en")
        bot._failure_text(translator, "access_locked", "en")
        self.assertEqual(self.snap()["question_errors"], 3)

    def test_counters_are_noops_when_the_feature_is_off(self) -> None:
        with patch.object(bot, "_weekly_analytics", None):
            bot._count("questions")
            bot._count_active(MagicMock(), 5)  # must not raise or touch anything
        self.assertEqual(self.snap()["questions"], 0)

    def test_a_failing_store_is_swallowed(self) -> None:
        broken = MagicMock()
        broken.record.side_effect = RuntimeError("locked")
        broken.active.side_effect = RuntimeError("locked")
        with patch.object(bot, "_weekly_analytics", broken):
            bot._count("questions")
            with patch.object(bot, "_has_full_access", return_value=True):
                bot._count_active(MagicMock(), 5)

    def test_activity_uses_the_tier_at_the_time(self) -> None:
        with patch.object(bot, "_has_full_access", side_effect=[False, True]):
            bot._count_active(MagicMock(), 1)
            bot._count_active(MagicMock(), 2)
        snap = self.snap()
        self.assertEqual((snap["free"], snap["paid"]), (1, 1))


class FeedbackCountingTests(_Base, unittest.IsolatedAsyncioTestCase):
    async def _vote(self, action: str, entry) -> AsyncMock:
        query = AsyncMock()
        translator = Translator(str(Path(__file__).parent.parent / "translations.json"))
        with patch("bot.feedback_store") as store:
            store.pop.return_value = entry
            await bot._handle_feedback_callback(query, MagicMock(), translator, "en", action)
        return query

    async def test_live_votes_are_counted_and_expired_ones_are_not(self) -> None:
        entry = SimpleNamespace(provider="p", model="m", latency_ms=1.0, lang="en", route="local")
        await self._vote(f"{bot.ACTION_FEEDBACK}_up_r1", entry)
        await self._vote(f"{bot.ACTION_FEEDBACK}_up_r2", entry)
        await self._vote(f"{bot.ACTION_FEEDBACK}_down_r3", entry)
        await self._vote(f"{bot.ACTION_FEEDBACK}_down_r4", None)  # expired button
        snap = self.snap()
        self.assertEqual((snap["likes"], snap["dislikes"]), (2, 1))


class _Reply:
    def __init__(self) -> None:
        self.photos = 0
        self.documents = 0
        self.fail_photo = False

    async def reply_photo(self, photo, **kwargs) -> None:
        if self.fail_photo:
            raise RuntimeError("photo refused")
        self.photos += 1

    async def reply_document(self, document, **kwargs) -> None:
        self.documents += 1


class DeliveryCountingTests(_Base, unittest.IsolatedAsyncioTestCase):
    def _image(self):
        from brainy_core.images import GeneratedImage

        return GeneratedImage(
            data=b"\xff\xd8\xff x",
            mime_type="image/jpeg",
            extension="jpg",
            model="m",
            latency_ms=1.0,
        )

    def _update(self, message):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=1),
            effective_user=SimpleNamespace(id=2, is_bot=False),
            message=message,
            effective_message=message,
        )

    async def test_a_picture_is_counted_once_it_is_delivered(self) -> None:
        message = _Reply()
        await bot._send_drawn_image(self._update(message), self._image(), "en")
        self.assertEqual((message.photos, self.snap()["images_sent"]), (1, 1))

    async def test_a_picture_sent_as_a_file_is_counted_too(self) -> None:
        message = _Reply()
        message.fail_photo = True
        with patch.object(bot, "_send_with_retry", side_effect=_retry_once):
            await bot._send_drawn_image(self._update(message), self._image(), "en")
        self.assertEqual((message.documents, self.snap()["images_sent"]), (1, 1))

    async def test_a_reminder_is_counted_only_when_delivered(self) -> None:
        from brainy_core.tasks import AsyncTaskStore, Schedule, TaskStore

        raw = TaskStore(str(Path(self.dir.name) / "tasks.sqlite3"))
        self.addCleanup(raw.close)
        raw.add(
            7,
            "reminder",
            "вода",
            Schedule(repeat="once", at=time.time() - 60),
            "",
            "ru",
            now=time.time() - 120,
        )
        sent: list[dict] = []

        class _TgBot:
            async def send_message(self, **kwargs):
                sent.append(kwargs)
                return SimpleNamespace(message_id=1)

        translator = Translator(str(Path(__file__).parent.parent / "translations.json"))
        application = SimpleNamespace(
            bot=_TgBot(), bot_data={"translator": translator, "access_store": None}
        )
        runner = bot._build_task_runner(application, AsyncTaskStore(raw))
        self.assertEqual(await runner.tick(), 1)
        self.assertEqual(len(sent), 1)
        self.assertEqual(self.snap()["tasks_completed"], 1)


async def _retry_once(operation):
    return await operation()


class WorkerCountingTests(_Base, unittest.IsolatedAsyncioTestCase):
    async def test_each_question_taken_from_the_queue_is_counted_with_its_chat(self) -> None:
        from brainy_core.scheduling import StablePriorityQueue
        from brainy_core.routing import RouteIntent

        queue = StablePriorityQueue(maxsize=2)
        done = asyncio.Event()
        application = SimpleNamespace(bot_data={"llm_semaphore": asyncio.Semaphore(1)})
        context = SimpleNamespace(
            application=application, bot=object(), chat_data={"language": "en"}
        )
        update = SimpleNamespace(message=SimpleNamespace())
        await queue.put(1, bot.Request(update, context, 7, "q", "en", RouteIntent.LOCAL))

        async def handler(update, context, query, *, language=None, images=(), documents=()):
            done.set()

        async def typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        translator = Translator(str(Path(__file__).parent.parent / "translations.json"))
        with (
            patch.object(bot, "fast_reply_handler", handler),
            patch.object(bot, "send_typing_periodically", typing),
            patch.object(bot, "_has_full_access", return_value=False),
        ):
            task = asyncio.create_task(
                bot.worker("t", queue, {"translator": translator, "chat_locks": {}})
            )
            await asyncio.wait_for(done.wait(), 1)
            await asyncio.wait_for(queue.join(), 1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        snap = self.snap()
        self.assertEqual((snap["questions"], snap["active"], snap["free"]), (1, 1, 1))


class ScheduledRequestCountingTests(_Base, unittest.IsolatedAsyncioTestCase):
    async def test_a_delivered_scheduled_answer_is_counted(self) -> None:
        from brainy_core.tasks import AsyncTaskStore, Schedule, TaskStore
        from test_bot_lifecycle import _RequestProvider

        raw = TaskStore(str(Path(self.dir.name) / "t.sqlite3"))
        self.addCleanup(raw.close)
        task = raw.add(
            7,
            "request",
            "сводка",
            Schedule(repeat="daily", hour=8),
            "Europe/Berlin",
            "ru",
            now=time.time() - 120,
        )
        raw._conn.execute("UPDATE tasks SET next_run = ? WHERE id = ?", (time.time() - 1, task.id))
        translator = Translator(str(Path(__file__).parent.parent / "translations.json"))
        application = SimpleNamespace(
            bot=SimpleNamespace(),
            bot_data={
                "translator": translator,
                "access_store": None,
                "inference_provider": _RequestProvider(),
                "web_agent": None,
            },
        )
        sent: list[str] = []

        async def capture(target, text, **kwargs):
            sent.append(text)

        with patch.object(bot, "send_rich", capture):
            ran = await bot._build_request_runner(application, AsyncTaskStore(raw)).tick()
        self.assertEqual((ran, len(sent)), (1, 1))
        self.assertEqual(self.snap()["tasks_completed"], 1)


class WeeklyReportJobTests(_Base, unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.now = _ts("2026-12-21T06:00:00")  # Monday: reports the week of the 14th
        self.sent: list[str] = []
        self.deliver = True

        async def send(key, text, *, cooldown=None):
            self.sent.append(text)
            return self.deliver

        alerter = MagicMock()
        alerter.send = send
        patcher = patch.object(bot.ops_alerts, "get_alerter", return_value=alerter)
        patcher.start()
        self.addCleanup(patcher.stop)
        time_patch = patch.object(bot.time, "time", lambda: self.now)
        time_patch.start()
        self.addCleanup(time_patch.stop)
        # Activity during the week that has just ended.
        self.now = _ts("2026-12-16")
        self.analytics.record("questions", 4)
        self.analytics.active(1, paid=False)
        self.now = _ts("2026-12-21T06:00:00")

    async def test_reports_the_finished_week_once_and_erases_user_tags(self) -> None:
        await bot._weekly_report(MagicMock())
        self.assertEqual(len(self.sent), 1)
        self.assertIn("🧠", self.sent[0])
        self.assertIn("Ответов запрошено: 4", self.sent[0])
        self.assertTrue(self.analytics.has_report(WEEK))
        tags = self.analytics._db.execute("SELECT COUNT(*) FROM active_users").fetchone()[0]
        self.assertEqual(tags, 0)
        await bot._weekly_report(MagicMock())  # the retry job must not repeat it
        self.assertEqual(len(self.sent), 1)

    async def test_failed_delivery_keeps_the_week_open_and_is_retried(self) -> None:
        self.deliver = False
        await bot._weekly_report(MagicMock())
        self.assertFalse(self.analytics.has_report(WEEK))
        self.assertEqual(self.snap()["questions"], 4)
        self.deliver = True
        await bot._weekly_report(MagicMock())
        self.assertTrue(self.analytics.has_report(WEEK))
        self.assertEqual(len(self.sent), 2)

    async def test_an_empty_week_sends_nothing(self) -> None:
        self.now = _ts("2026-12-28T06:00:00")  # reports the week of the 21st: no data
        await bot._weekly_report(MagicMock())
        self.assertEqual(self.sent, [])

    async def test_next_week_shows_the_change_against_this_one(self) -> None:
        await bot._weekly_report(MagicMock())
        self.now = _ts("2026-12-23")
        self.analytics.record("questions", 9)
        self.now = _ts("2026-12-28T06:00:00")
        await bot._weekly_report(MagicMock())
        self.assertIn("Ответов запрошено: 9 (+5)", self.sent[1])

    async def test_missed_tags_of_older_weeks_are_dropped(self) -> None:
        self.now = _ts("2026-12-02")
        self.analytics.active(99, paid=False)  # a week that never got reported
        self.now = _ts("2026-12-21T06:00:00")
        await bot._weekly_report(MagicMock())
        weeks = {r[0] for r in self.analytics._db.execute("SELECT week FROM active_users")}
        self.assertEqual(weeks, set())

    async def test_the_job_does_nothing_when_the_feature_is_off(self) -> None:
        with patch.object(bot, "_weekly_analytics", None):
            await bot._weekly_report(MagicMock())
        self.assertEqual(self.sent, [])


class ConfigTests(unittest.TestCase):
    def test_off_by_default(self) -> None:
        self.assertFalse(config.Settings.from_env({}).weekly_report_enabled)

    def test_enabled_needs_the_alert_command(self) -> None:
        settings = config.Settings.from_env({"WEEKLY_REPORT_ENABLED": "true"})
        with self.assertRaises(config.ConfigurationError):
            settings.validate()
        ok = config.Settings.from_env(
            {"WEEKLY_REPORT_ENABLED": "true", "OPS_ALERT_COMMAND": "hermes send -t telegram:-1"}
        )
        ok.validate()


if __name__ == "__main__":
    unittest.main()
