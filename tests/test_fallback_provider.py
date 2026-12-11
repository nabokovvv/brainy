import unittest

from brainy_core.inference import (
    ToolSpec,
    ChatMessage,
    ChatRequest,
    ChatResult,
    ChatStreamEvent,
    ProviderHealth,
    ProviderModel,
    ProviderUnavailableError,
)
from brainy_core.providers.fallback import FallbackInferenceProvider


class _Provider:
    def __init__(self, name: str, result: ChatResult | None = None, error=None):
        self._model = ProviderModel(name, f"{name}-model", name == "ollama")
        self.result = result
        self.error = error
        self.calls = 0
        self.closed = False

    @property
    def model(self):
        return self._model

    async def chat(self, request):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result

    async def health(self):
        return ProviderHealth(self.model, self.error is None, 1)

    async def aclose(self):
        self.closed = True


class _StreamingProvider(_Provider):
    def __init__(self, name: str, events=None, error=None):
        super().__init__(name, error=error)
        self.events = events or []

    async def stream_chat(self, request):
        self.calls += 1
        if self.error:
            raise self.error
        for event in self.events:
            yield event


class FallbackInferenceProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_uses_primary_and_preserves_actual_model(self):
        actual = ProviderModel("omnirouter", "gemma-4-31b", False)
        primary = _StreamingProvider(
            "omnirouter",
            [
                ChatStreamEvent(delta="OK"),
                ChatStreamEvent(result=ChatResult("OK", actual, 10)),
            ],
        )
        fallback = _Provider(
            "ollama", ChatResult("local", ProviderModel("ollama", "local", True), 20)
        )
        provider = FallbackInferenceProvider(primary, fallback)

        events = [
            event
            async for event in provider.stream_chat(
                ChatRequest(messages=(ChatMessage("user", "hello"),))
            )
        ]

        self.assertEqual(events[0].delta, "OK")
        self.assertEqual(events[-1].result.model.name, "gemma-4-31b")
        self.assertEqual(fallback.calls, 0)

    async def test_stream_failure_falls_back_to_ollama(self):
        primary = _StreamingProvider(
            "omnirouter", error=ProviderUnavailableError("omnirouter", 503)
        )
        local_model = ProviderModel("ollama", "gemma4:e2b", True)
        fallback = _Provider("ollama", ChatResult("local", local_model, 20))
        provider = FallbackInferenceProvider(primary, fallback)

        events = [
            event
            async for event in provider.stream_chat(
                ChatRequest(messages=(ChatMessage("user", "hello"),))
            )
        ]

        self.assertEqual(events[-1].result.text, "local")
        self.assertEqual(fallback.calls, 1)

    async def test_primary_result_and_actual_model_are_preserved(self):
        actual = ProviderModel("omnirouter", "vendor/actual-model", False)
        primary = _Provider("omnirouter", ChatResult("remote", actual, 10))
        fallback = _Provider(
            "ollama", ChatResult("local", ProviderModel("ollama", "local", True), 20)
        )
        provider = FallbackInferenceProvider(primary, fallback)

        result = await provider.chat(ChatRequest(messages=(ChatMessage("user", "hello"),)))

        self.assertEqual(result.text, "remote")
        self.assertEqual(result.model.name, "vendor/actual-model")
        self.assertEqual(fallback.calls, 0)

    async def test_provider_error_falls_back_to_ollama(self):
        primary = _Provider("omnirouter", error=ProviderUnavailableError("omnirouter", 503))
        local_model = ProviderModel("ollama", "gemma4:e2b", True)
        fallback = _Provider("ollama", ChatResult("local", local_model, 20))
        provider = FallbackInferenceProvider(primary, fallback)

        result = await provider.chat(ChatRequest(messages=(ChatMessage("user", "hello"),)))

        self.assertEqual(result.text, "local")
        self.assertEqual(result.model.provider, "ollama")
        self.assertEqual(fallback.calls, 1)


_TOOL = ToolSpec(name="web_search", description="Search.", parameters={"type": "object"})


def _tool_request() -> ChatRequest:
    return ChatRequest(messages=(ChatMessage("user", "latest news"),), tools=(_TOOL,))


class FallbackToolRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_request_is_not_sent_to_a_fallback_without_tools(self):
        # The local fallback would drop the tool specs and answer from memory as
        # if it had searched, so the failure must reach the caller instead.
        primary = _Provider("omnirouter", error=ProviderUnavailableError("omnirouter", 503))
        primary.supports_tools = True
        fallback = _Provider(
            "ollama", ChatResult("local", ProviderModel("ollama", "local", True), 20)
        )
        provider = FallbackInferenceProvider(primary, fallback)

        self.assertTrue(provider.supports_tools)
        with self.assertRaises(ProviderUnavailableError):
            await provider.chat(_tool_request())
        self.assertEqual(fallback.calls, 0)

    async def test_streamed_tool_request_is_not_sent_to_a_fallback_without_tools(self):
        primary = _StreamingProvider(
            "omnirouter", error=ProviderUnavailableError("omnirouter", 503)
        )
        fallback = _Provider(
            "ollama", ChatResult("local", ProviderModel("ollama", "local", True), 20)
        )
        provider = FallbackInferenceProvider(primary, fallback)

        with self.assertRaises(ProviderUnavailableError):
            async for _ in provider.stream_chat(_tool_request()):
                pass
        self.assertEqual(fallback.calls, 0)

    async def test_tool_request_never_falls_back_even_to_a_tool_capable_provider(self):
        # A different provider answers "нарисуй лису" with a sentence that says
        # the picture was made, without ever calling the tool (measured on the
        # local model). Handing a tool request on would turn that into a lie the
        # user pays for, so the failure must reach the caller instead.
        primary = _Provider("omnirouter", error=ProviderUnavailableError("omnirouter", 503))
        fallback = _Provider(
            "other", ChatResult("ok", ProviderModel("other", "tool-model", False), 20)
        )
        fallback.supports_tools = True

        with self.assertRaises(ProviderUnavailableError):
            await FallbackInferenceProvider(primary, fallback).chat(_tool_request())
        self.assertEqual(fallback.calls, 0)

    async def test_supports_tools_follows_the_primary(self):
        primary = _Provider("ollama")
        fallback = _Provider("other")
        fallback.supports_tools = True

        self.assertFalse(FallbackInferenceProvider(primary, fallback).supports_tools)


if __name__ == "__main__":
    unittest.main()
