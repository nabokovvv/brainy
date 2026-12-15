from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from brainy_core import (
    ChatMessage,
    ChatRequest,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ToolCall,
    ToolSpec,
)
from brainy_core.providers.remote import DailyRequestBudget, OpenAICompatibleRemoteProvider


def _request() -> ChatRequest:
    return ChatRequest(messages=(ChatMessage("user", "private multilingual prompt"),))


class RemoteInferenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_retryable_status_without_extra_budget_charge(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, request=request)
            return httpx.Response(
                200,
                json={
                    "model": "vendor/model",
                    "choices": [{"message": {"content": "Добре."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                },
                request=request,
            )

        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "budget.json", provider="nvidia", limit=2)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAICompatibleRemoteProvider(
                    provider_name="nvidia",
                    base_url="https://integrate.api.nvidia.com/v1",
                    api_key="test-key",
                    model="vendor/model",
                    client=client,
                    budget=budget,
                    sleep=lambda _: _no_sleep(),
                )
                result = await provider.chat(_request())

            self.assertEqual(result.text, "Добре.")
            self.assertEqual(calls, 2)
            self.assertEqual(budget.used, 1)

    async def test_rate_limiter_wait_does_not_consume_request_timeout(self) -> None:
        # Pacing behind the shared RPM limiter is not request latency: a wait
        # longer than timeout_seconds must not fail the request as a timeout.
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "vendor/model",
                    "choices": [{"message": {"content": "Ok."}, "finish_reason": "stop"}],
                },
                request=request,
            )

        class SlowRateBudget:
            async def acquire(self) -> None:
                import asyncio

                await asyncio.sleep(0.3)

        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "budget.json", provider="nvidia", limit=2)
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAICompatibleRemoteProvider(
                    provider_name="nvidia",
                    base_url="https://integrate.api.nvidia.com/v1",
                    api_key="test-key",
                    model="vendor/model",
                    client=client,
                    budget=budget,
                    rate_budget=SlowRateBudget(),
                    timeout_seconds=0.1,
                )
                result = await provider.chat(_request())

            self.assertEqual(result.text, "Ok.")
            self.assertLess(result.latency_ms, 250)

    async def test_auth_error_is_not_retried(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(401, request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAICompatibleRemoteProvider(
                    provider_name="openrouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="test-key",
                    model="vendor/model:free",
                    client=client,
                    budget=DailyRequestBudget(
                        Path(tmp) / "budget.json", provider="openrouter", limit=50
                    ),
                )
                with self.assertRaises(ProviderRequestError):
                    await provider.chat(_request())

        self.assertEqual(calls, 1)

    async def test_daily_budget_fails_closed_before_network(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={}, request=request)

        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "budget.json", provider="openrouter", limit=1)
            self.assertTrue(budget.reserve())
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAICompatibleRemoteProvider(
                    provider_name="openrouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="test-key",
                    model="vendor/model:free",
                    client=client,
                    budget=budget,
                )
                with self.assertRaises(ProviderUnavailableError):
                    await provider.chat(_request())

        self.assertEqual(calls, 0)

    async def test_corrupt_budget_fails_closed_instead_of_resetting_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "budget.json"
            path.write_text("{broken", encoding="utf-8")
            budget = DailyRequestBudget(path, provider="openrouter", limit=50)

            self.assertFalse(budget.reserve())
            self.assertEqual(budget.used, 50)

    async def test_streaming_uses_bearer_auth_and_pinned_model(self) -> None:
        captured: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                content=(
                    b'data: {"model":"vendor/model:free","choices":[{"delta":{"content":"Hola"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":"."},"finish_reason":"stop"}]}\n\n'
                    b'data: {"choices":[],"usage":{"total_tokens":3}}\n\n'
                    b"data: [DONE]\n\n"
                ),
                request=request,
            )

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = OpenAICompatibleRemoteProvider(
                    provider_name="openrouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="test-key",
                    model="vendor/model:free",
                    client=client,
                    budget=DailyRequestBudget(
                        Path(tmp) / "budget.json", provider="openrouter", limit=50
                    ),
                )
                events = [event async for event in provider.stream_chat(_request())]

        self.assertEqual([event.delta for event in events[:-1]], ["Hola", "."])
        self.assertEqual(events[-1].result.text, "Hola.")
        payload = json.loads(captured[0].content)
        self.assertEqual(payload["model"], "vendor/model:free")
        self.assertEqual(captured[0].headers["authorization"], "Bearer test-key")
        self.assertNotIn("private multilingual prompt", str(events[-1].result.model))


SEARCH_TOOL = ToolSpec(
    name="web_search",
    description="Search the web.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)


def _tool_provider(client: httpx.AsyncClient, tmp: str) -> OpenAICompatibleRemoteProvider:
    return OpenAICompatibleRemoteProvider(
        provider_name="omnirouter",
        base_url="http://127.0.0.1:20131/v1",
        api_key="test-key",
        model="brainy-fast",
        client=client,
        budget=DailyRequestBudget(Path(tmp) / "budget.json", provider="omnirouter", limit=50),
    )


class RemoteToolCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_tools_and_tool_messages_use_the_openai_wire_format(self) -> None:
        captured: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={"model": "m", "choices": [{"message": {"content": "Final."}}]},
                request=request,
            )

        call = ToolCall(id="call_1", name="web_search", arguments='{"query": "rust"}')
        request = ChatRequest(
            messages=(
                ChatMessage("user", "latest rust?"),
                ChatMessage("assistant", "", tool_calls=(call,)),
                ChatMessage("tool", "[1] Rust 1.99", tool_call_id="call_1"),
            ),
            tools=(SEARCH_TOOL,),
        )
        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                result = await _tool_provider(client, tmp).chat(request)

        self.assertEqual(result.text, "Final.")
        self.assertEqual(result.tool_calls, ())
        payload = json.loads(captured[0].content)
        self.assertEqual(
            payload["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web.",
                        "parameters": SEARCH_TOOL.parameters,
                    },
                }
            ],
        )
        self.assertEqual(
            payload["messages"][1],
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "rust"}'},
                    }
                ],
            },
        )
        self.assertEqual(
            payload["messages"][2],
            {"role": "tool", "tool_call_id": "call_1", "content": "[1] Rust 1.99"},
        )

    async def test_plain_request_sends_no_tools_field(self) -> None:
        captured: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={"model": "m", "choices": [{"message": {"content": "Hi."}}]},
                request=request,
            )

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                await _tool_provider(client, tmp).chat(_request())

        self.assertNotIn("tools", json.loads(captured[0].content))

    async def test_chat_returns_tool_calls_when_content_is_null(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "fc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": '{"query":"rust stable"}',
                                        },
                                    },
                                    {
                                        "type": "function",
                                        "function": {
                                            "name": "read_page",
                                            "arguments": {"url": "u"},
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                },
                request=request,
            )

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                result = await _tool_provider(client, tmp).chat(_request())

        self.assertEqual(result.text, "")
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(
            result.tool_calls,
            (
                ToolCall(id="fc_1", name="web_search", arguments='{"query":"rust stable"}'),
                # Missing id and pre-decoded arguments are normalized.
                ToolCall(id="call_1", name="read_page", arguments='{"url": "u"}'),
            ),
        )

    async def test_chat_rejects_malformed_tool_calls_and_empty_replies(self) -> None:
        bodies = (
            {"choices": [{"message": {"content": None, "tool_calls": [{"function": {}}]}}]},
            {"choices": [{"message": {"content": None, "tool_calls": "web_search"}}]},
            {"choices": [{"message": {"content": None}}]},
        )
        for body in bodies:

            async def handler(request: httpx.Request, body=body) -> httpx.Response:
                return httpx.Response(200, json={"model": "m", **body}, request=request)

            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    with self.assertRaises(ProviderResponseError):
                        await _tool_provider(client, tmp).chat(_request())

    async def test_stream_assembles_tool_calls_split_across_chunks(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            chunks = (
                {"model": "openai/gpt-oss-120b", "choices": [{"delta": {"role": "assistant"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "fc_9",
                                        "type": "function",
                                        "function": {"name": "web_search", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": '{"que'}}]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": 'ry":"rust"}'}},
                                    {"index": 1, "id": "fc_10", "function": {"name": "read_page"}},
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                {"choices": [], "usage": {"total_tokens": 9}},
            )
            body = (
                "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=body.encode(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                events = [
                    event
                    async for event in _tool_provider(client, tmp).stream_chat(
                        ChatRequest(messages=(ChatMessage("user", "q"),), tools=(SEARCH_TOOL,))
                    )
                ]

        self.assertEqual(len(events), 1)
        result = events[0].result
        self.assertEqual(result.text, "")
        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(result.model.name, "openai/gpt-oss-120b")
        self.assertEqual(
            result.tool_calls,
            (
                ToolCall(id="fc_9", name="web_search", arguments='{"query":"rust"}'),
                ToolCall(id="fc_10", name="read_page", arguments="{}"),
            ),
        )

    async def test_stream_without_text_or_tool_calls_is_still_an_error(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                request=request,
            )

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(ProviderResponseError):
                    async for _ in _tool_provider(client, tmp).stream_chat(_request()):
                        pass


async def _no_sleep() -> None:
    return None


if __name__ == "__main__":
    unittest.main()


def _sse(*parts: str) -> bytes:
    body = b"".join(
        b'data: {"choices":[{"delta":{"content":' + json.dumps(p).encode() + b"}}]}\n\n"
        for p in parts
    )
    return body + b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


class LongStreamTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self, client: httpx.AsyncClient, tmp: str) -> OpenAICompatibleRemoteProvider:
        return OpenAICompatibleRemoteProvider(
            provider_name="omnirouter",
            base_url="http://127.0.0.1:20131/v1",
            api_key="test-key",
            model="brainy-chat",
            client=client,
            timeout_seconds=1,
            budget=DailyRequestBudget(Path(tmp) / "budget.json", provider="omnirouter", limit=50),
        )

    async def test_a_long_stream_outlives_the_request_timeout_while_chunks_keep_coming(
        self,
    ) -> None:
        async def slow_body():
            for index in range(6):
                await asyncio.sleep(0.3)  # 1.8 s in total, the request timeout is 1 s
                yield (
                    b'data: {"choices":[{"delta":{"content":"p' + str(index).encode() + b'"}}]}\n\n'
                )
            yield b"data: [DONE]\n\n"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=slow_body(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = self._provider(client, tmp)
                with self.assertRaises(ProviderTimeoutError):
                    _ = [event async for event in provider.stream_chat(_request())]
                events = [
                    event
                    async for event in provider.stream_long(
                        _request(), idle_seconds=1, total_seconds=10
                    )
                ]
        self.assertEqual(events[-1].result.text, "p0p1p2p3p4p5")

    async def test_a_long_stream_fails_on_silence_long_before_its_outer_bound(self) -> None:
        async def stalls():
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            await asyncio.sleep(30)
            yield b"data: [DONE]\n\n"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=stalls(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = self._provider(client, tmp)
                started = asyncio.get_running_loop().time()
                with self.assertRaises(ProviderTimeoutError):
                    _ = [
                        event
                        async for event in provider.stream_long(
                            _request(), idle_seconds=0.3, total_seconds=20
                        )
                    ]
                self.assertLess(asyncio.get_running_loop().time() - started, 3)

    async def test_a_long_stream_that_never_starts_fails_on_the_idle_bound(self) -> None:
        async def silent():
            await asyncio.sleep(30)
            yield b"data: [DONE]\n\n"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=silent(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = self._provider(client, tmp)
                started = asyncio.get_running_loop().time()
                with self.assertRaises(ProviderTimeoutError):
                    _ = [
                        event
                        async for event in provider.stream_long(
                            _request(), idle_seconds=0.3, total_seconds=20
                        )
                    ]
                self.assertLess(asyncio.get_running_loop().time() - started, 3)

    async def test_the_long_stream_still_has_an_outer_bound(self) -> None:
        async def endless():
            while True:
                await asyncio.sleep(0.05)
                yield b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=endless(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = self._provider(client, tmp)
                with self.assertRaises(ProviderTimeoutError):
                    _ = [
                        event
                        async for event in provider.stream_long(
                            _request(), idle_seconds=0.5, total_seconds=0.5
                        )
                    ]

    async def test_the_long_stream_accepts_more_than_the_ordinary_byte_cap(self) -> None:
        chunk = "я" * 4000
        body = _sse(*([chunk] * 300))  # ~2.4 MB of SSE
        self.assertGreater(len(body), 2 * 1024 * 1024)

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body, request=request)

        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                provider = self._provider(client, tmp)
                with self.assertRaises(ProviderResponseError):
                    _ = [event async for event in provider.stream_chat(_request())]
                events = [
                    event
                    async for event in provider.stream_long(
                        _request(), idle_seconds=5, total_seconds=10
                    )
                ]
        self.assertEqual(len(events[-1].result.text), 4000 * 300)

    def test_a_request_may_ask_for_a_32k_answer_but_not_more(self) -> None:
        ChatRequest(messages=(ChatMessage("user", "x"),), max_output_tokens=32_768)
        with self.assertRaises(ValueError):
            ChatRequest(messages=(ChatMessage("user", "x"),), max_output_tokens=32_769)
