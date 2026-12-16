"""prompts.toml: what the owner edits must match what the code fills in."""

from __future__ import annotations

import tomllib
import unittest

from brainy_core import prompts
from brainy_core.persona import ALL_PERSONAS
from brainy_core.use_cases import build_fast_chat_request


class PromptsFileTests(unittest.TestCase):
    def test_the_shipped_file_matches_the_code(self) -> None:
        self.assertEqual(prompts.validate(), len(prompts.SCHEMA))

    def test_every_persona_has_a_text(self) -> None:
        for persona in ALL_PERSONAS:
            with self.subTest(persona=persona):
                self.assertIn(f"personas.{persona}", prompts.SCHEMA)

    def test_wrapped_lines_become_one_paragraph(self) -> None:
        text = prompts.text("free.chat")
        self.assertNotIn("\n", text)
        self.assertNotIn("  ", text)

    def _broken(self, old: str, new: str) -> str:
        raw = prompts.PROMPTS_PATH.read_text(encoding="utf-8")
        self.assertIn(old, raw)
        return raw.replace(old, new, 1)

    def test_a_dropped_placeholder_stops_the_start(self) -> None:
        raw = self._broken("that with /tasks. {zone}", "that with /tasks.")
        with self.assertRaisesRegex(
            prompts.PromptsError, r"paid\.tasks\.rule: missing placeholder"
        ):
            prompts.parse(raw)

    def test_an_unknown_placeholder_stops_the_start(self) -> None:
        raw = self._broken("Today is {today} (UTC).", "Today is {date} (UTC).")
        with self.assertRaisesRegex(prompts.PromptsError, "unknown placeholder"):
            prompts.parse(raw)

    def test_a_missing_or_misspelt_prompt_stops_the_start(self) -> None:
        raw = self._broken("\nchat_tools_failed = '''", "\nchat_tool_failed = '''")
        with self.assertRaises(prompts.PromptsError) as caught:
            prompts.parse(raw)
        self.assertIn("paid.chat_tools_failed: missing", str(caught.exception))
        self.assertIn("paid.chat_tool_failed: not used by the bot", str(caught.exception))

    def test_broken_toml_is_reported(self) -> None:
        with self.assertRaisesRegex(prompts.PromptsError, "not valid TOML"):
            prompts.parse("[free\nchat = 'x'")

    def test_an_edit_reaches_the_request(self) -> None:
        raw = self._broken("Do not invent facts.", "Never make things up.")
        edited = prompts.parse(raw)
        self.assertIn("Never make things up.", edited["free.chat"])
        tomllib.loads(raw)


class FreeAndPaidPlainChatTests(unittest.TestCase):
    def test_free_says_it_cannot_remind(self) -> None:
        system = build_fast_chat_request("напомни", "ru").messages[0].content
        self.assertIn("cannot set reminders", system)

    def test_free_plan_says_what_it_can_do_and_what_a_code_opens(self) -> None:
        system = build_fast_chat_request("что ты умеешь?", "ru", free_plan=True).messages[0].content
        self.assertIn("You are in free mode", system)
        self.assertIn("/code", system)
        for feature in ("search the web", "draw pictures", "reminders", "watch web pages"):
            self.assertIn(feature, system)

    def test_a_paid_user_without_tools_is_not_told_it_is_free_mode(self) -> None:
        for kwargs in ({}, {"tools_failed": True}):
            with self.subTest(**kwargs):
                system = build_fast_chat_request("hi", "ru", **kwargs).messages[0].content
                self.assertNotIn("free mode", system)

    def test_paid_with_broken_tools_says_it_failed(self) -> None:
        system = build_fast_chat_request("напомни", "ru", tools_failed=True).messages[0].content
        self.assertNotIn("cannot set reminders", system)
        self.assertIn("send the request again", system)
        self.assertIn("never say you cannot do it", system)


if __name__ == "__main__":
    unittest.main()
