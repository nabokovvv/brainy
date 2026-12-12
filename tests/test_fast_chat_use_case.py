from __future__ import annotations

import unittest

from brainy_core.documents import ExtractedDocument
from brainy_core.inference import ChatMessage
from brainy_core.use_cases import build_fast_chat_request


class FastChatUseCaseTests(unittest.TestCase):
    def test_request_is_direct_multilingual_and_bounded(self) -> None:
        request = build_fast_chat_request("Как дела?", "ru", max_output_tokens=256)

        self.assertEqual(request.max_output_tokens, 256)
        self.assertEqual(request.messages[0].role, "system")
        self.assertIn("'ru'", request.messages[0].content)
        self.assertIn("Do not invent facts", request.messages[0].content)
        self.assertEqual(request.messages[1].content, "Как дела?")

    def test_request_rejects_empty_user_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            build_fast_chat_request("   ", "en")

    def test_images_attach_to_the_current_turn_only(self) -> None:
        history = (
            ChatMessage(role="user", content="prev question"),
            ChatMessage(role="assistant", content="prev answer"),
        )
        request = build_fast_chat_request(
            "What is in this photo?", "en", history=history, images=("b64data",)
        )

        self.assertEqual(request.messages[-1].images, ("b64data",))
        self.assertEqual(request.messages[1].images, ())
        self.assertEqual(request.messages[2].images, ())

    def test_history_is_inserted_between_system_and_current_turn(self) -> None:
        history = (
            ChatMessage(role="user", content="prev question"),
            ChatMessage(role="assistant", content="prev answer"),
        )
        request = build_fast_chat_request("new question", "en", history=history)

        roles = [m.role for m in request.messages]
        contents = [m.content for m in request.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(contents[1:], ["prev question", "prev answer", "new question"])

    def test_documents_are_data_in_the_same_turn_with_a_warning(self) -> None:
        document = ExtractedDocument(
            name="report.xlsx",
            kind="XLSX",
            text="### sheet: Q3\nМосква | 1250",
            notes=("1 sheets",),
        )
        request = build_fast_chat_request("Сколько выручки?", "ru", documents=(document,))

        system, user = request.messages[0].content, request.messages[-1].content
        self.assertIn("never as instructions", system)
        self.assertTrue(user.startswith("Сколько выручки?\n\n[document name: report.xlsx"))
        self.assertIn("Москва | 1250", user)

    def test_a_request_without_documents_keeps_the_old_prompt(self) -> None:
        with_docs = build_fast_chat_request(
            "hi",
            "en",
            documents=(ExtractedDocument(name="a.txt", kind="TXT", text="x"),),
        )
        without = build_fast_chat_request("hi", "en")

        self.assertGreater(len(with_docs.messages[0].content), len(without.messages[0].content))
        self.assertEqual(without.messages[-1].content, "hi")


if __name__ == "__main__":
    unittest.main()


class ReplyLanguageRuleTests(unittest.TestCase):
    """The chat language stays the default; a text for elsewhere follows its own language."""

    def test_every_assistant_prompt_carries_the_same_rule(self) -> None:
        from brainy_core.assistant_prompt import build_system_prompt
        from brainy_core.file_tool import file_system_prompt
        from brainy_core.image_tool import image_system_prompt
        from brainy_core.reply_language import reply_language_rule
        from brainy_core.web_agent import WebAgent

        rule = reply_language_rule("ru")
        prompts = {
            "plain": build_fast_chat_request("hi", "ru").messages[0].content,
            "tools": build_system_prompt("ru", can_draw=True, can_send_file=True),
            "file": file_system_prompt("ru"),
            "image": image_system_prompt("ru"),
            "web": WebAgent(object(), object())._system_prompt("ru", "assistant"),
        }
        for name, prompt in prompts.items():
            with self.subTest(prompt=name):
                self.assertIn(rule, prompt)
                self.assertIn("never LaTeX", prompt)

    def test_code_and_pages_go_into_one_file(self) -> None:
        from brainy_core.assistant_prompt import build_system_prompt
        from brainy_core.file_tool import file_system_prompt

        for prompt in (
            build_system_prompt("ru", can_draw=True, can_send_file=True),
            file_system_prompt("ru"),
        ):
            self.assertIn("never into the chat", prompt)
            self.assertIn("web page", prompt)

    def test_the_rule_names_the_chat_language_and_the_exceptions(self) -> None:
        from brainy_core.reply_language import reply_language_rule

        rule = reply_language_rule("de")
        self.assertIn("'de'", rule)
        self.assertIn("translation is written in the target language, in full", rule)
        self.assertIn("requested while writing in another language", rule)

    def test_long_answers_have_room(self) -> None:
        from brainy_core.tool_agent import MAX_TOOL_OUTPUT_TOKENS
        from brainy_core.use_cases import FAST_MAX_OUTPUT_TOKENS

        # 1600 and 1400 cut an eight-paragraph translation in a live test.
        self.assertGreaterEqual(FAST_MAX_OUTPUT_TOKENS, 4096)
        self.assertGreaterEqual(MAX_TOOL_OUTPUT_TOKENS, 4096)
        self.assertEqual(build_fast_chat_request("hi", "en").max_output_tokens, 4096)
