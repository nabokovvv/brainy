"""Unit tests for the provider-neutral inference contracts."""

from __future__ import annotations

import unittest

from brainy_core.inference import (
    MAX_IMAGES_PER_MESSAGE,
    ChatMessage,
    ChatRequest,
    ToolCall,
    ToolSpec,
)


class ChatMessageImageTests(unittest.TestCase):
    def test_accepts_text_with_no_images(self) -> None:
        message = ChatMessage(role="user", content="hello")
        self.assertEqual(message.images, ())

    def test_accepts_an_image_with_empty_caption(self) -> None:
        message = ChatMessage(role="user", content="", images=("YmFzZTY0",))
        self.assertEqual(message.content, "")
        self.assertEqual(message.images, ("YmFzZTY0",))

    def test_rejects_empty_content_and_no_images(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            ChatMessage(role="user", content="   ")

    def test_rejects_too_many_images(self) -> None:
        images = tuple(f"img{i}" for i in range(MAX_IMAGES_PER_MESSAGE + 1))
        with self.assertRaisesRegex(ValueError, "at most"):
            ChatMessage(role="user", content="caption", images=images)

    def test_rejects_blank_image_entries(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty base64"):
            ChatMessage(role="user", content="caption", images=("",))

    def test_images_is_normalized_to_a_tuple(self) -> None:
        message = ChatMessage(role="user", content="caption", images=["a", "b"])
        self.assertEqual(message.images, ("a", "b"))


class ToolContractTests(unittest.TestCase):
    def test_assistant_may_carry_tool_calls_without_text(self) -> None:
        call = ToolCall(id="c1", name="web_search", arguments='{"query": "x"}')
        message = ChatMessage(role="assistant", content="", tool_calls=[call])
        self.assertEqual(message.tool_calls, (call,))

    def test_only_assistant_may_carry_tool_calls(self) -> None:
        call = ToolCall(id="c1", name="web_search")
        with self.assertRaisesRegex(ValueError, "Only assistant"):
            ChatMessage(role="user", content="hi", tool_calls=(call,))

    def test_tool_message_must_name_the_call_it_answers(self) -> None:
        with self.assertRaisesRegex(ValueError, "tool_call_id"):
            ChatMessage(role="tool", content="result")
        message = ChatMessage(role="tool", content="result", tool_call_id="c1")
        self.assertEqual(message.tool_call_id, "c1")

    def test_tool_call_id_is_rejected_on_other_roles(self) -> None:
        with self.assertRaisesRegex(ValueError, "Only tool messages"):
            ChatMessage(role="user", content="hi", tool_call_id="c1")

    def test_tool_call_and_spec_reject_blank_names(self) -> None:
        with self.assertRaises(ValueError):
            ToolCall(id="c1", name=" ")
        with self.assertRaises(ValueError):
            ToolCall(id="", name="web_search")
        with self.assertRaises(ValueError):
            ToolSpec(name="", description="d", parameters={})

    def test_request_rejects_duplicate_tool_names(self) -> None:
        spec = ToolSpec(name="web_search", description="Search.", parameters={"type": "object"})
        messages = (ChatMessage(role="user", content="hi"),)
        self.assertEqual(ChatRequest(messages=messages, tools=[spec]).tools, (spec,))
        with self.assertRaisesRegex(ValueError, "unique"):
            ChatRequest(messages=messages, tools=(spec, spec))


if __name__ == "__main__":
    unittest.main()
