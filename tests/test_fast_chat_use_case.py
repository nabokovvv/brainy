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
