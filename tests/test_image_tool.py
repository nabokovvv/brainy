from __future__ import annotations

import asyncio
import json
import unittest

from brainy_core.image_tool import (
    MAX_IMAGES_PER_REPLY,
    TOOL_GENERATE_IMAGE,
    ImageToolAgent,
)
from brainy_core.images import ImageError, GeneratedImage
from brainy_core.inference import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    ProviderModel,
    ProviderResponseError,
    ToolCall,
)

MODEL = ProviderModel("stub", "stub-model", False)


def _picture(model: str = "vendor/one") -> GeneratedImage:
    return GeneratedImage(
        data=b"\xff\xd8\xff picture",
        mime_type="image/jpeg",
        extension="jpg",
        model=model,
        latency_ms=1200.0,
    )


def _result(text: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> ChatResult:
    return ChatResult(text=text, model=MODEL, latency_ms=10.0, tool_calls=tool_calls)


def _call(name: str = TOOL_GENERATE_IMAGE, **arguments: object) -> ToolCall:
    return ToolCall(
        id=f"call-{name}",
        name=name,
        arguments=json.dumps(arguments or {"prompt": "a red fox"}),
    )


class _Provider:
    """Replays a script of results and records every request it was given."""

    supports_tools = True

    def __init__(self, *results: ChatResult) -> None:
        self._results = list(results)
        self.requests: list[ChatRequest] = []

    @property
    def model(self) -> ProviderModel:
        return MODEL

    async def chat(self, request: ChatRequest) -> ChatResult:
        self.requests.append(request)
        return self._results.pop(0)

    async def stream_chat(self, request: ChatRequest):
        result = await self.chat(request)
        yield type("Event", (), {"delta": result.text, "result": None})()
        yield type("Event", (), {"delta": "", "result": result})()


class _FailingProvider(_Provider):
    async def chat(self, request: ChatRequest) -> ChatResult:
        from brainy_core.inference import ProviderTimeoutError

        raise ProviderTimeoutError(MODEL.provider)


class _Generator:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> GeneratedImage:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return _picture()


class ImageToolAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_model_draws_when_the_message_asks_for_a_picture(self) -> None:
        provider = _Provider(
            _result(tool_calls=(_call(prompt="a red fox in snow, watercolour"),)),
            _result("Готово."),
        )
        generate = _Generator()
        progress: list[int] = []

        reply = await ImageToolAgent(provider, generate).run(
            "нарисуй лису на снегу", "ru", on_progress=lambda: progress.append(1)
        )

        self.assertEqual(reply.text, "Готово.")
        self.assertEqual(generate.prompts, ["a red fox in snow, watercolour"])
        self.assertEqual(len(reply.images), 1)
        self.assertEqual(reply.tool_calls, 1)
        self.assertEqual(progress, [1])
        # The tool was offered on both steps and the answer is the model's own.
        self.assertEqual([spec.name for spec in provider.requests[0].tools], [TOOL_GENERATE_IMAGE])
        self.assertEqual(provider.requests[1].messages[-1].role, "tool")

    async def test_an_ordinary_question_never_reaches_the_generator(self) -> None:
        provider = _Provider(_result("Париж — столица Франции."))
        generate = _Generator()

        reply = await ImageToolAgent(provider, generate).run("какая столица Франции?", "ru")

        self.assertEqual(reply.images, ())
        self.assertEqual(generate.prompts, [])
        self.assertEqual(reply.tool_calls, 0)

    async def test_the_tool_is_not_offered_when_pictures_are_disallowed(self) -> None:
        provider = _Provider(_result("Отвечаю текстом."))
        generate = _Generator()

        reply = await ImageToolAgent(provider, generate).run(
            "нарисуй лису", "ru", allow_images=False
        )

        self.assertEqual(reply.images, ())
        self.assertEqual(provider.requests[0].tools, ())

    async def test_a_tool_call_is_refused_when_pictures_are_disallowed(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("Не могу."))
        generate = _Generator()

        reply = await ImageToolAgent(provider, generate).run(
            "нарисуй лису", "ru", allow_images=False
        )

        self.assertEqual(reply.images, ())
        self.assertEqual(generate.prompts, [])
        tool_message = provider.requests[1].messages[-1]
        self.assertEqual(tool_message.role, "tool")

    async def test_the_model_is_told_it_failed_without_the_provider_reason(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("Не вышло."))
        generate = _Generator(ImageError("unavailable", 502))

        reply = await ImageToolAgent(provider, generate).run("нарисуй лису", "ru")

        tool_message = provider.requests[1].messages[-1].content
        self.assertEqual(reply.images, ())
        self.assertNotIn("502", tool_message)
        self.assertNotIn("unavailable", tool_message)

    async def test_a_filtered_picture_is_reported_as_a_failure(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("Не вышло."))
        generate = _Generator(ImageError("filtered"))

        await ImageToolAgent(provider, generate).run("нарисуй лису", "ru")

        tool_message = provider.requests[1].messages[-1].content
        self.assertIn("could not be generated", tool_message)
        self.assertNotIn("filtered", tool_message)

    async def test_an_exhausted_allowance_says_so_and_offers_no_retry(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("Лимит."))
        generate = _Generator(ImageError("limit"))

        await ImageToolAgent(provider, generate).run("нарисуй лису", "ru")

        tool_message = provider.requests[1].messages[-1].content
        self.assertIn("allowance", tool_message)

    async def test_the_prompt_never_appears_in_what_the_model_reads_back(self) -> None:
        provider = _Provider(
            _result(tool_calls=(_call(prompt="secret subject 42"),)), _result("Готово.")
        )

        await ImageToolAgent(provider, _Generator()).run("нарисуй", "ru")

        tool_message = provider.requests[1].messages[-1].content
        self.assertNotIn("secret subject 42", tool_message)

    async def test_an_unknown_tool_is_rejected(self) -> None:
        provider = _Provider(_result(tool_calls=(_call("web_search"),)), _result("Ок."))

        reply = await ImageToolAgent(provider, _Generator()).run("привет", "ru")

        self.assertEqual(reply.images, ())
        self.assertIn("unknown tool", provider.requests[1].messages[-1].content)

    async def test_missing_or_empty_prompt_is_an_error_to_the_model(self) -> None:
        empty_object = ToolCall(id="call-empty", name=TOOL_GENERATE_IMAGE, arguments="{}")
        for call in (_call(prompt=""), _call(prompt="   "), _call(prompt=7), empty_object):
            with self.subTest(arguments=call.arguments):
                provider = _Provider(_result(tool_calls=(call,)), _result("Ок."))
                generate = _Generator()

                await ImageToolAgent(provider, generate).run("нарисуй", "ru")

                self.assertEqual(generate.prompts, [])
                self.assertIn("non-empty", provider.requests[1].messages[-1].content)

    async def test_no_more_than_the_allowed_number_of_pictures(self) -> None:
        calls = tuple(_call(prompt=f"picture {index}") for index in range(MAX_IMAGES_PER_REPLY + 1))
        provider = _Provider(_result(tool_calls=calls), _result("Готово."))
        generate = _Generator()

        reply = await ImageToolAgent(provider, generate).run("нарисуй три", "ru")

        self.assertEqual(len(reply.images), MAX_IMAGES_PER_REPLY)
        self.assertEqual(len(generate.prompts), MAX_IMAGES_PER_REPLY)

    async def test_a_slow_generator_is_cut_off_and_reported(self) -> None:
        async def slow(prompt: str) -> GeneratedImage:
            await asyncio.sleep(1.0)
            return _picture()

        provider = _Provider(_result(tool_calls=(_call(),)), _result("Долго."))

        reply = await ImageToolAgent(provider, slow, tool_timeout_seconds=0.01).run("нарисуй", "ru")

        self.assertEqual(reply.images, ())
        self.assertIn("could not be generated", provider.requests[1].messages[-1].content)

    async def test_a_provider_failure_is_raised_for_the_caller_to_fall_back(self) -> None:
        with self.assertRaises(Exception):
            await ImageToolAgent(_FailingProvider(), _Generator()).run("привет", "ru")

    async def test_pictures_are_kept_when_the_model_never_writes_a_sentence(self) -> None:
        # The pictures cost quota; losing them because the model forgot its text
        # would spend the allowance for nothing.
        provider = _Provider(_result(tool_calls=(_call(),)), _result(tool_calls=(_call(),)))

        reply = await ImageToolAgent(provider, _Generator(), max_steps=2).run("нарисуй", "ru")

        self.assertGreaterEqual(len(reply.images), 1)
        self.assertEqual(reply.text, "")

    async def test_an_empty_closing_turn_after_a_picture_keeps_the_picture(self) -> None:
        # Live: gemma4:e2b drew, then answered with nothing; the provider calls
        # that an invalid response and the picture used to be lost with it.
        class EmptyAfterPicture(_Provider):
            async def chat(self, request: ChatRequest) -> ChatResult:
                if self.requests:
                    self.requests.append(request)
                    raise ProviderResponseError(MODEL.provider)
                return await super().chat(request)

        provider = EmptyAfterPicture(_result(tool_calls=(_call(),)))

        reply = await ImageToolAgent(provider, _Generator()).run("нарисуй кота", "ru")

        self.assertEqual(len(reply.images), 1)
        self.assertEqual(reply.text, "")

    async def test_an_empty_answer_without_a_picture_is_still_an_error(self) -> None:
        class Empty(_Provider):
            async def chat(self, request: ChatRequest) -> ChatResult:
                raise ProviderResponseError(MODEL.provider)

        with self.assertRaises(ProviderResponseError):
            await ImageToolAgent(Empty(), _Generator()).run("привет", "ru")

    async def test_a_model_that_only_asks_for_an_unknown_tool_never_answers(self) -> None:
        provider = _Provider(
            _result(tool_calls=(_call("web_search"),)), _result(tool_calls=(_call("web_search"),))
        )

        with self.assertRaises(ProviderResponseError):
            await ImageToolAgent(provider, _Generator(), max_steps=2).run("найди", "ru")

    async def test_an_answer_cut_off_by_the_token_limit_is_retried_with_room(self) -> None:
        # A reasoning model can spend the whole budget thinking: finish_reason
        # 'length' with no text and no tool call. Answering with nothing while
        # having paid for the call is the worst outcome.
        provider = _Provider(
            ChatResult(text="", model=MODEL, latency_ms=10, finish_reason="length"),
            _result("Держите ответ."),
        )

        reply = await ImageToolAgent(provider, _Generator()).run("привет", "ru")

        self.assertEqual(reply.text, "Держите ответ.")
        self.assertEqual(len(provider.requests), 2)
        self.assertGreater(
            provider.requests[1].max_output_tokens, provider.requests[0].max_output_tokens
        )

    async def test_the_document_turn_is_not_replaced_by_the_bare_question(self) -> None:
        turn = ChatMessage(role="user", content="вопрос\n[document: a.pdf] текст")
        provider = _Provider(_result("Ок."))

        await ImageToolAgent(provider, _Generator()).run(
            "вопрос", "ru", user_message=turn, system_suffix="SUFFIX"
        )

        messages = provider.requests[0].messages
        self.assertEqual(messages[-1].content, turn.content)
        self.assertIn("SUFFIX", messages[0].content)

    async def test_history_is_passed_through_before_the_new_turn(self) -> None:
        provider = _Provider(_result("Ок."))
        history = [ChatMessage(role="user", content="old question")]

        await ImageToolAgent(provider, _Generator()).run("new", "ru", history=history)

        messages = provider.requests[0].messages
        self.assertEqual([m.role for m in messages], ["system", "user", "user"])
        self.assertEqual(messages[1].content, "old question")


if __name__ == "__main__":
    unittest.main()
