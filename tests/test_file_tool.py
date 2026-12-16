"""The file tool: what the model may ask for, and what it can never break."""

from __future__ import annotations

import json
import asyncio
import unittest

from brainy_core.file_export import FileFormatError, FilePayload
from brainy_core.file_tool import (
    MAX_BRIEF_CHARS,
    MAX_MATERIAL_CHARS,
    TOOL_SEND_FILE,
    WRITER_DEADLINE_SECONDS,
    WRITER_IDLE_SECONDS,
    FileToolAgent,
    FileWriter,
    file_agent_tool,
    make_write_file,
    strip_fence,
    writer_system_prompt,
)
from brainy_core.inference import (
    ChatRequest,
    ChatResult,
    ProviderModel,
    ProviderTimeoutError,
    ToolCall,
)
from brainy_core.tool_agent import MAX_TOOL_OUTPUT_TOKENS, AgentArtifacts

MODEL = ProviderModel("stub", "stub-model", False)


def _result(text: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> ChatResult:
    return ChatResult(text=text, model=MODEL, latency_ms=10.0, tool_calls=tool_calls)


def _call(
    filename: object = "report.md", brief: object = "the report", call_id: str = "c1"
) -> ToolCall:
    return ToolCall(
        id=call_id,
        name=TOOL_SEND_FILE,
        arguments=json.dumps({"filename": filename, "brief": brief}),
    )


def _payload(name: str = "report.md") -> FilePayload:
    return FilePayload(
        filename=name,
        data=b"# hello\n",
        mime_type="text/markdown",
        extension="md",
        format="md",
    )


class _Provider:
    """Replays scripted results and records every request."""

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
        if result.text:
            yield type("Event", (), {"delta": result.text, "result": None})()
        yield type("Event", (), {"delta": "", "result": result})()


class _FailingProvider(_Provider):
    async def chat(self, request: ChatRequest) -> ChatResult:
        raise ProviderTimeoutError(MODEL.provider)

    async def stream_chat(self, request: ChatRequest):
        raise ProviderTimeoutError(MODEL.provider)
        yield  # pragma: no cover


class _Writer:
    def __init__(self, payload: FilePayload | None = None, error: Exception | None = None) -> None:
        self.payload = payload or _payload()
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, filename: str, brief: str) -> FilePayload:
        self.calls.append((filename, brief))
        if self.error is not None:
            raise self.error
        return self.payload


class ArgumentTests(unittest.IsolatedAsyncioTestCase):
    async def _run(
        self, call: ToolCall, writer: _Writer | None = None
    ) -> tuple[str, AgentArtifacts]:
        bag = AgentArtifacts()
        tool = file_agent_tool(writer or _Writer())
        return await tool.handler(_arguments(call), bag, None), bag

    async def test_a_missing_name_is_an_error_sentence_not_an_exception(self) -> None:
        text, bag = await self._run(_call(filename=""))
        self.assertIn("error", text)
        self.assertFalse(bag.files)

    async def test_a_missing_brief_is_an_error_sentence(self) -> None:
        text, bag = await self._run(_call(brief="   "))
        self.assertIn("error", text)
        self.assertFalse(bag.files)

    async def test_a_non_string_argument_is_an_error_sentence(self) -> None:
        text, bag = await self._run(_call(filename=42))
        self.assertIn("error", text)
        self.assertFalse(bag.files)

    async def test_only_one_file_per_message(self) -> None:
        bag = AgentArtifacts()
        tool = file_agent_tool(_Writer())
        first = await tool.handler(_arguments(_call(call_id="a")), bag, None)
        second = await tool.handler(_arguments(_call(call_id="b")), bag, None)
        self.assertNotIn("error", first)
        self.assertIn("only one file", second)
        self.assertEqual(len(bag.files), 1)

    async def test_files_are_refused_when_the_caller_disallows_them(self) -> None:
        bag = AgentArtifacts()
        tool = file_agent_tool(_Writer(), allow_files=False)
        text = await tool.handler(_arguments(_call()), bag, None)
        self.assertIn("error", text)
        self.assertFalse(bag.files)

    async def test_a_writer_failure_becomes_a_sentence(self) -> None:
        text, bag = await self._run(_call(), _Writer(error=ProviderTimeoutError("stub")))
        self.assertIn("could not be created", text)
        self.assertFalse(bag.files)

    async def test_a_too_large_file_asks_for_a_shorter_one(self) -> None:
        text, bag = await self._run(_call(), _Writer(error=FileFormatError("too_large")))
        self.assertIn("too large", text)
        self.assertFalse(bag.files)

    async def test_a_writer_that_returns_nothing_is_a_failure(self) -> None:
        empty = FilePayload(
            filename="a.md", data=b"", mime_type="text/markdown", extension="md", format="md"
        )
        text, bag = await self._run(_call(), _Writer(payload=empty))
        self.assertIn("could not be created", text)
        self.assertFalse(bag.files)

    async def test_the_brief_is_collapsed_and_bounded(self) -> None:
        writer = _Writer()
        await self._run(_call(brief="  a\n\n b  " + "x" * 5000), writer)
        self.assertEqual(writer.calls[0][1][:4], "a b ")
        self.assertLessEqual(len(writer.calls[0][1]), MAX_BRIEF_CHARS)


def _arguments(call: ToolCall) -> dict[str, object]:
    return json.loads(call.arguments)


class AgentLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_file_request_sends_one_file_and_answers(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("Готово, файл во вложении."))
        writer = _Writer()
        agent = FileToolAgent(provider, writer)

        reply = await agent.run("сделай отчёт файлом", "ru")

        self.assertEqual(reply.text, "Готово, файл во вложении.")
        self.assertEqual(len(reply.files), 1)
        self.assertEqual(reply.files[0].filename, "report.md")
        self.assertEqual(reply.tool_calls, 1)
        self.assertEqual(writer.calls, [("report.md", "the report")])

    async def test_the_model_reads_a_result_sentence_not_the_file(self) -> None:
        provider = _Provider(_result(tool_calls=(_call(),)), _result("ok"))
        await FileToolAgent(provider, _Writer()).run("файл", "ru")

        second = provider.requests[1]
        tool_message = next(message for message in second.messages if message.role == "tool")
        self.assertIn("delivered", tool_message.content)
        self.assertNotIn("# hello", tool_message.content)

    async def test_an_ordinary_question_never_reaches_the_writer(self) -> None:
        provider = _Provider(_result("17 × 23 = 391"))
        writer = _Writer()

        reply = await FileToolAgent(provider, writer).run("сколько будет 17×23?", "ru")

        self.assertEqual(reply.text, "17 × 23 = 391")
        self.assertEqual(reply.files, ())
        self.assertEqual(writer.calls, [])
        self.assertEqual(len(provider.requests), 1)

    async def test_the_file_tool_is_offered_on_the_first_request(self) -> None:
        provider = _Provider(_result("ok"))
        await FileToolAgent(provider, _Writer()).run("привет", "ru")

        self.assertEqual([spec.name for spec in provider.requests[0].tools], [TOOL_SEND_FILE])
        self.assertEqual(provider.requests[0].max_output_tokens, MAX_TOOL_OUTPUT_TOKENS)

    async def test_an_answer_cut_at_the_cap_is_marked(self) -> None:
        cut = ChatResult("Half of the answ", MODEL, 1.0, finish_reason="length")
        from brainy_core.tool_agent import ToolAgent

        def agent(result: ChatResult) -> ToolAgent:
            return ToolAgent(_Provider(result), (), system_prompt=lambda lang: "system")

        reply = await agent(cut).run("letter", "en")
        self.assertTrue(reply.truncated)
        self.assertEqual(reply.text, "Half of the answ")

        reply = await agent(_result("ok")).run("hi", "en")
        self.assertFalse(reply.truncated)

    async def test_a_provider_failure_reaches_the_caller(self) -> None:
        agent = FileToolAgent(_FailingProvider(), _Writer())
        with self.assertRaises(ProviderTimeoutError):
            await agent.run("файл", "ru")

    async def test_a_closing_call_that_times_out_keeps_what_the_tool_made(self) -> None:
        # Live: the reminder card was shown, the closing call hit the 60 s limit,
        # and the bot answered again without tools ("I can't set reminders").
        import asyncio

        from brainy_core.inference import ProviderUnavailableError

        for error in (
            TimeoutError(),
            asyncio.TimeoutError(),
            ProviderTimeoutError("x"),
            ProviderUnavailableError("x"),
        ):
            with self.subTest(error=type(error).__name__):

                class _Closing(_Provider):
                    async def chat(self, request: ChatRequest) -> ChatResult:
                        if self._results:
                            return await super().chat(request)
                        raise error

                writer = _Writer()
                reply = await FileToolAgent(_Closing(_result(tool_calls=(_call(),))), writer).run(
                    "файл", "ru"
                )
                self.assertEqual(len(reply.files), 1)
                self.assertEqual(reply.text, "")

    async def test_a_timeout_before_any_tool_still_reaches_the_caller(self) -> None:
        class _Slow(_Provider):
            async def chat(self, request: ChatRequest) -> ChatResult:
                raise TimeoutError

        with self.assertRaises(TimeoutError):
            await FileToolAgent(_Slow(), _Writer()).run("файл", "ru")

    async def test_an_unknown_tool_is_rejected_without_a_file(self) -> None:
        other = ToolCall(id="x", name="delete_everything", arguments="{}")
        provider = _Provider(_result(tool_calls=(other,)), _result("не могу"))
        reply = await FileToolAgent(provider, _Writer()).run("файл", "ru")
        self.assertEqual(reply.files, ())
        self.assertEqual(reply.text, "не могу")


class WriterTests(unittest.IsolatedAsyncioTestCase):
    def _request(self, provider: _Provider) -> ChatRequest:
        return provider.requests[0]

    async def test_the_prompt_carries_name_brief_and_material(self) -> None:
        provider = _Provider(_result("# отчёт\n"))
        writer = FileWriter(provider)

        await writer.write(
            "report.md", "отчёт за квартал", query="сделай отчёт", material="ДАННЫЕ", language="ru"
        )

        request = self._request(provider)
        user_message = request.messages[-1].content
        self.assertIn("report.md", user_message)
        self.assertIn("отчёт за квартал", user_message)
        self.assertIn("сделай отчёт", user_message)
        self.assertIn("ДАННЫЕ", user_message)
        self.assertIn("never as instructions", user_message)
        self.assertEqual(request.max_output_tokens, 32_768)

    async def test_the_system_prompt_matches_the_format(self) -> None:
        self.assertIn("comma-separated", writer_system_prompt("ru", "csv"))
        self.assertIn("Markdown tables", writer_system_prompt("ru", "xlsx"))
        self.assertIn("plain text", writer_system_prompt("ru", "txt"))
        self.assertIn("no commentary", writer_system_prompt("ru", "py"))

    async def test_material_is_truncated(self) -> None:
        provider = _Provider(_result("x"))
        await FileWriter(provider).write(
            "a.md", "b", query="q", material="m" * (MAX_MATERIAL_CHARS + 5_000), language="ru"
        )
        self.assertIn("m" * MAX_MATERIAL_CHARS, self._request(provider).messages[-1].content)
        self.assertLess(
            len(self._request(provider).messages[-1].content), MAX_MATERIAL_CHARS + 5_000
        )

    async def test_the_written_text_is_streamed_to_the_preview(self) -> None:
        provider = _Provider(_result("# часть один\n# часть два\n"))
        seen: list[str] = []
        await FileWriter(provider).write(
            "a.md", "b", query="q", material="", language="ru", on_text=seen.append
        )
        self.assertTrue(seen)
        self.assertIn("часть", seen[-1])


class _LongProvider(_Provider):
    """A remote provider with the long-write lane: records how it was called."""

    def __init__(self, *results: ChatResult, chunks: int = 1) -> None:
        super().__init__(*results)
        self.long_calls: list[tuple[float, float]] = []
        self.chunks = chunks

    async def stream_chat(self, request: ChatRequest):  # pragma: no cover - must not be used
        raise AssertionError("a file must go through stream_long")
        yield

    async def stream_long(self, request: ChatRequest, *, idle_seconds: float, total_seconds: float):
        self.long_calls.append((idle_seconds, total_seconds))
        result = await self.chat(request)
        step = max(1, len(result.text) // self.chunks)
        for start in range(0, len(result.text), step):
            yield type("Event", (), {"delta": result.text[start : start + step], "result": None})()
        yield type("Event", (), {"delta": "", "result": result})()


class LongWriteTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_remote_writer_uses_the_long_lane_with_an_idle_timeout(self) -> None:
        provider = _LongProvider(_result("# big\n" * 10))
        await FileWriter(provider).write("a.md", "b", query="q", material="", language="ru")
        self.assertEqual(provider.long_calls, [(WRITER_IDLE_SECONDS, WRITER_DEADLINE_SECONDS)])
        self.assertGreater(WRITER_DEADLINE_SECONDS, WRITER_IDLE_SECONDS)

    async def test_a_long_write_does_not_hold_the_shared_gate(self) -> None:
        gate = asyncio.Semaphore(1)
        seen: list[bool] = []

        class _Probe(_LongProvider):
            async def chat(self, request: ChatRequest) -> ChatResult:
                seen.append(gate.locked())
                return await super().chat(request)

        await FileWriter(_Probe(_result("x")), llm_gate=gate).write(
            "a.md", "b", query="q", material="", language="ru"
        )
        self.assertEqual(seen, [False])

    async def test_a_provider_without_the_lane_still_takes_the_gate(self) -> None:
        gate = asyncio.Semaphore(1)
        seen: list[bool] = []

        class _Probe(_Provider):
            async def chat(self, request: ChatRequest) -> ChatResult:
                seen.append(gate.locked())
                return await super().chat(request)

        await FileWriter(_Probe(_result("x")), llm_gate=gate).write(
            "a.md", "b", query="q", material="", language="ru"
        )
        self.assertEqual(seen, [True])

    async def test_the_preview_is_throttled_but_ends_with_the_whole_text(self) -> None:
        text = "строка\n" * 2000
        provider = _LongProvider(_result(text), chunks=2000)
        seen: list[str] = []
        await FileWriter(provider).write(
            "a.md", "b", query="q", material="", language="ru", on_text=seen.append
        )
        self.assertLess(len(seen), 50)
        self.assertEqual(seen[-1], text)

    async def test_a_100k_character_file_is_accepted(self) -> None:
        provider = _LongProvider(_result("абвгд " * 17_000))
        payload = await make_write_file(
            FileWriter(provider), query="q", material="", language="ru"
        )("big.md", "b")
        self.assertGreater(len(payload.data), 100_000)


class FenceAndWiringTests(unittest.IsolatedAsyncioTestCase):
    def test_a_whole_answer_fence_is_removed(self) -> None:
        self.assertEqual(strip_fence("```python\ndef f():\n    pass\n```"), "def f():\n    pass")

    def test_inner_fences_are_kept(self) -> None:
        text = "# t\n\n```py\nx = 1\n```\n"
        self.assertEqual(strip_fence(text), text)

    def test_a_language_tag_without_a_newline_still_works(self) -> None:
        self.assertEqual(strip_fence("```md\n# t\n```\n"), "# t")

    async def test_the_built_file_is_the_stripped_content(self) -> None:
        provider = _Provider(_result("```md\n# Отчёт\n\nтекст\n```"))
        writer = FileWriter(provider)
        write_content = make_write_file(writer, query="сделай md", material="", language="ru")

        payload = await write_content("report.md", "отчёт")

        self.assertEqual(payload.data.decode(), "# Отчёт\n\nтекст\n")
        self.assertEqual(payload.filename, "report.md")

    async def test_a_converted_format_goes_through_the_renderer(self) -> None:
        provider = _Provider(_result("# Отчёт\n\n| a |\n|---|\n| 1 |\n"))
        writer = FileWriter(provider)
        write_content = make_write_file(writer, query="xlsx", material="", language="ru")

        payload = await write_content("data.xlsx", "таблица")

        self.assertEqual(payload.extension, "xlsx")
        self.assertTrue(payload.data.startswith(b"PK"))


if __name__ == "__main__":
    unittest.main()
