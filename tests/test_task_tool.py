"""schedule_reminder: the model can only put a card in front of the user."""

from __future__ import annotations

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from brainy_core.assistant_prompt import build_system_prompt, tool_rules
from brainy_core.task_tool import (
    PROPOSE_LIMIT,
    PROPOSE_SHOWN,
    REMINDER_TOOL,
    RESULT_FAILED,
    RESULT_LIMIT,
    RESULT_SHOWN,
    reminder_agent_tool,
    reminder_rule,
)
from brainy_core.tasks import MAX_TEXT_CHARS
from brainy_core.tool_agent import AgentArtifacts
from brainy_core.use_cases import build_fast_chat_request

NOW = datetime(2026, 12, 15, 14, 35, tzinfo=ZoneInfo("Europe/Berlin")).timestamp()


class ReminderToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.drafts: list = []
        self.outcome = PROPOSE_SHOWN
        self.bag = AgentArtifacts()

    def tool(self, known_tz: str = "Europe/Berlin"):
        async def propose(draft) -> str:
            self.drafts.append(draft)
            return self.outcome

        return reminder_agent_tool(propose, known_tz=known_tz, clock=lambda: NOW)

    async def call(self, arguments: dict, known_tz: str = "Europe/Berlin") -> str:
        return await self.tool(known_tz).handler(arguments, self.bag, None)

    async def test_a_valid_request_becomes_a_card_and_nothing_else(self) -> None:
        result = await self.call({"text": "  позвонить\nв банк ", "in_minutes": 20})
        self.assertEqual(result, RESULT_SHOWN)
        self.assertEqual(len(self.drafts), 1)
        draft = self.drafts[0]
        self.assertEqual(draft.text, "позвонить в банк")
        self.assertEqual(draft.schedule.at, NOW + 1200)
        self.assertEqual(self.bag.cards, ["schedule_reminder"])
        self.assertTrue(self.bag.any)

    async def test_the_model_is_told_nothing_is_saved_yet(self) -> None:
        self.assertIn("Nothing is saved", RESULT_SHOWN)
        self.assertIn("do not say the reminder is set", RESULT_SHOWN)

    async def test_the_text_is_capped(self) -> None:
        await self.call({"text": "я" * 5000, "in_minutes": 5})
        self.assertEqual(len(self.drafts[0].text), MAX_TEXT_CHARS)

    async def test_missing_text_or_schedule_shows_no_card(self) -> None:
        for arguments in (
            {"in_minutes": 5},
            {"text": "   ", "in_minutes": 5},
            {"text": 5, "in_minutes": 5},
            {"text": "вода"},
            {"text": "вода", "time": "25:99"},
        ):
            with self.subTest(arguments=arguments):
                result = await self.call(arguments)
                self.assertTrue(result.startswith("error:"), result)
        self.assertEqual(self.drafts, [])
        self.assertFalse(self.bag.any)

    async def test_a_clock_time_without_a_known_zone_asks_instead_of_guessing(self) -> None:
        result = await self.call({"text": "вода", "time": "09:00"}, known_tz="")
        self.assertIn("time zone is not known", result)
        self.assertEqual(self.drafts, [])

    async def test_a_relative_time_works_without_a_zone(self) -> None:
        result = await self.call({"text": "вода", "in_minutes": 30}, known_tz="")
        self.assertEqual(result, RESULT_SHOWN)
        self.assertEqual(self.drafts[0].tz, "")

    async def test_a_zone_named_in_the_call_is_used_and_carried_on_the_draft(self) -> None:
        result = await self.call(
            {"text": "вода", "time": "09:00", "repeat": "daily", "timezone": "Asia/Tokyo"},
            known_tz="",
        )
        self.assertEqual(result, RESULT_SHOWN)
        self.assertEqual(self.drafts[0].tz, "Asia/Tokyo")

    async def test_an_unknown_zone_is_refused(self) -> None:
        result = await self.call({"text": "вода", "time": "09:00", "timezone": "Mars/Olympus"})
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(self.drafts, [])

    async def test_one_card_per_message(self) -> None:
        await self.call({"text": "раз", "in_minutes": 5})
        result = await self.call({"text": "два", "in_minutes": 6})
        self.assertTrue(result.startswith("error:"))
        self.assertEqual(len(self.drafts), 1)

    async def test_at_the_limit_the_model_is_told_and_no_card_counts(self) -> None:
        self.outcome = PROPOSE_LIMIT
        self.assertEqual(await self.call({"text": "вода", "in_minutes": 5}), RESULT_LIMIT)
        self.assertFalse(self.bag.any)

    async def test_a_card_that_could_not_be_shown_is_an_error(self) -> None:
        self.outcome = "boom"
        self.assertEqual(await self.call({"text": "вода", "in_minutes": 5}), RESULT_FAILED)
        self.assertFalse(self.bag.any)

    def test_the_schema_asks_only_for_the_text(self) -> None:
        self.assertEqual(REMINDER_TOOL.parameters["required"], ["text"])
        self.assertNotIn("chat_id", REMINDER_TOOL.parameters["properties"])


class ReminderPromptTests(unittest.TestCase):
    def test_the_rule_carries_the_users_clock_when_the_zone_is_known(self) -> None:
        rule = reminder_rule("Europe/Berlin", "2026-12-15 14:35, Tuesday")
        self.assertIn("Europe/Berlin", rule)
        self.assertIn("2026-12-15 14:35, Tuesday", rule)
        self.assertIn("/tasks", rule)

    def test_without_a_zone_the_rule_says_to_ask(self) -> None:
        rule = reminder_rule("", "2026-12-15 13:35, Tuesday")
        self.assertIn("not known", rule)
        self.assertIn("ask which city", rule)

    def test_the_prompt_names_the_tool_only_when_it_is_offered(self) -> None:
        rule = reminder_rule("Europe/Berlin", "2026-12-15 14:35, Tuesday")
        with_tool = build_system_prompt("ru", can_send_file=True, reminder_rule=rule)
        alone = build_system_prompt("ru", reminder_rule=rule)
        without = build_system_prompt("ru", can_send_file=True)
        self.assertIn(rule, with_tool)
        self.assertIn(rule, alone)
        self.assertIn("without a tool", alone)
        self.assertNotIn("schedule_reminder", without)

    def test_the_web_rules_carry_it_too_and_stay_unchanged_without_it(self) -> None:
        rule = reminder_rule("", "now")
        self.assertEqual(tool_rules(can_draw=False, can_send_file=False), [])
        self.assertEqual(
            tool_rules(can_draw=False, can_send_file=False, reminder_rule=rule), [rule]
        )
        self.assertEqual(
            tool_rules(can_draw=True, can_send_file=True, reminder_rule=rule)[1:],
            tool_rules(can_draw=True, can_send_file=True),
        )

    def test_the_plain_path_never_promises_a_reminder(self) -> None:
        prompt = build_fast_chat_request("напомни завтра", "ru").messages[0].content
        self.assertIn("cannot set reminders", prompt)


if __name__ == "__main__":
    unittest.main()
