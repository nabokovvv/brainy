from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

from brainy_core.ops_alerts import AlertSettings, OpsAlerter, parse_command
from brainy_core.providers.web_search import (
    MonthlyQuotaLedger,
    ProviderConfig,
    RotatingSearchProvider,
    SearchUnavailableError,
    TavilySearchProvider,
    _current_month,
)
from brainy_core.search import SearchQuery


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Recorder:
    """Stands in for the delivery command: remembers every message."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / "sent.jsonl"
        self.command = (
            sys.executable,
            "-c",
            "import sys, json; open(sys.argv[1], 'a').write(json.dumps(sys.argv[2]) + '\\n')",
            str(self.path),
        )

    def messages(self) -> list[str]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()]


async def _drain(alerter: OpsAlerter) -> None:
    while alerter._tasks:
        await asyncio.gather(*list(alerter._tasks))


class AlerterTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_alerter_sends_nothing(self) -> None:
        alerter = OpsAlerter(AlertSettings())
        self.assertFalse(await alerter.send("k", "text"))
        alerter.record_user_error("error_generic")
        alerter.fire("k", "text")
        self.assertEqual(alerter._tasks, set())

    async def test_cooldown_throttles_same_key_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(Path(tmp))
            clock = Clock()
            alerter = OpsAlerter(
                AlertSettings(command=rec.command, cooldown_seconds=60), clock=clock
            )
            self.assertTrue(await alerter.send("a", "one"))
            self.assertFalse(await alerter.send("a", "two"))
            self.assertTrue(await alerter.send("b", "other"))
            clock.now += 61
            self.assertTrue(await alerter.send("a", "three"))
            self.assertEqual(rec.messages(), ["one", "other", "three"])

    async def test_error_burst_alerts_once_at_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(Path(tmp))
            clock = Clock()
            alerter = OpsAlerter(
                AlertSettings(command=rec.command, spike_threshold=3, spike_window_seconds=100),
                clock=clock,
            )
            alerter.record_user_error("error_generic")
            alerter.record_user_error("error_timeout")
            alerter.record_user_error("access_locked")  # not a failure reply
            await _drain(alerter)
            self.assertEqual(rec.messages(), [])
            alerter.record_user_error("web_unavailable")
            alerter.record_user_error("error_generic")
            await _drain(alerter)
            self.assertEqual(len(rec.messages()), 1)
            self.assertIn("3 ответов", rec.messages()[0])

    async def test_spread_out_errors_do_not_alert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(Path(tmp))
            clock = Clock()
            alerter = OpsAlerter(
                AlertSettings(command=rec.command, spike_threshold=3, spike_window_seconds=100),
                clock=clock,
            )
            for _ in range(10):
                alerter.record_user_error("error_generic")
                clock.now += 60
            await _drain(alerter)
            self.assertEqual(rec.messages(), [])

    async def test_broken_command_is_swallowed(self) -> None:
        alerter = OpsAlerter(AlertSettings(command=("/nonexistent/binary",)))
        self.assertFalse(await alerter.send("k", "text"))
        failing = OpsAlerter(AlertSettings(command=(sys.executable, "-c", "raise SystemExit(3)")))
        self.assertFalse(await failing.send("k", "text"))

    def test_parse_command(self) -> None:
        self.assertEqual(parse_command(None), ())
        self.assertEqual(parse_command("  "), ())
        self.assertEqual(
            parse_command("hermes send -t telegram:-100123"),
            ("hermes", "send", "-t", "telegram:-100123"),
        )


class QuotaEventTests(unittest.IsolatedAsyncioTestCase):
    def _ledger(self, tmp: str, limits: dict[str, int], events: list):
        path = Path(tmp) / "quota.json"
        configs = [ProviderConfig(name, "key", limit) for name, limit in limits.items()]
        ledger = MonthlyQuotaLedger(path, configs, on_event=lambda *args: events.append(args))
        return ledger, path

    async def test_warning_fires_once_at_eighty_percent(self) -> None:
        events: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ledger, _ = self._ledger(tmp, {"a": 5, "b": 5}, events)
            for _ in range(7):
                await ledger.reserve("a")
            self.assertEqual(events, [])
            await ledger.reserve("a")  # 5 used (a full) ; total 5 of 10
            await ledger.reserve("b")
            await ledger.reserve("b")
            await ledger.reserve("b")  # 8th request overall
            names = [event[0] for event in events]
            self.assertEqual(names, ["warn"])
            self.assertIn("8 из 10", events[0][2])
            await ledger.reserve("b")
            await ledger.reserve("b")
            self.assertEqual([event[0] for event in events], ["warn"])

    async def test_failed_and_disabled_fire_on_transition_only(self) -> None:
        events: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ledger, path = self._ledger(tmp, {"a": 5, "b": 5}, events)
            await ledger.reserve("a")
            await ledger.reserve("b")
            await ledger.mark_failed("a")
            self.assertEqual([e[0] for e in events], ["failed"])
            self.assertEqual(events[0][2], "a")
            await ledger.mark_failed("a")  # repeat: no second alert
            self.assertEqual([e[0] for e in events], ["failed"])
            await ledger.mark_failed("b")
            self.assertEqual([e[0] for e in events], ["failed", "failed", "disabled"])
            await ledger.disable_if_exhausted()  # already latched: silent
            self.assertEqual([e[0] for e in events].count("disabled"), 1)
            self.assertTrue(json.loads(path.read_text())["global_disabled"])
            self.assertEqual(events[0][1], _current_month())

    async def test_exhaustion_by_usage_fires_disabled(self) -> None:
        events: list = []
        with tempfile.TemporaryDirectory() as tmp:
            ledger, _ = self._ledger(tmp, {"a": 1}, events)
            await ledger.reserve("a")
            await ledger.disable_if_exhausted()
            self.assertEqual([e[0] for e in events], ["warn", "disabled"])

    async def test_callback_error_never_breaks_search_accounting(self) -> None:
        def boom(*_: str) -> None:
            raise RuntimeError("alert sink down")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quota.json"
            ledger = MonthlyQuotaLedger(path, [ProviderConfig("a", "key", 1)], on_event=boom)
            self.assertTrue(await ledger.reserve("a"))
            await ledger.mark_failed("a")
            self.assertTrue(await ledger.is_globally_disabled())

    async def test_end_to_end_rejected_key_alerts_then_web_is_off(self) -> None:
        events: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"error": "bad key"})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quota.json"
            config = ProviderConfig("tavily", "key", 100)
            ledger = MonthlyQuotaLedger(path, [config], on_event=lambda *a: events.append(a))
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = RotatingSearchProvider(
                    ((config, TavilySearchProvider(client, "key")),), ledger
                )
                with self.assertRaises(SearchUnavailableError):
                    await provider.search(SearchQuery("question", "en"))
            self.assertEqual([e[0] for e in events], ["failed", "disabled"])


if __name__ == "__main__":
    unittest.main()


class WiringTests(unittest.TestCase):
    def test_every_failure_reply_in_bot_counts_toward_the_burst_alert(self) -> None:
        source = (Path(__file__).resolve().parent.parent / "bot.py").read_text(encoding="utf-8")
        for key in ("error_generic", "error_timeout", "web_unavailable"):
            self.assertNotIn(f'translator.get_string("{key}"', source)
            self.assertNotIn(f'get_string(\n            "{key}"', source)
        self.assertIn("_failure_text(translator,", source)
