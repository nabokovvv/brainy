"""Bounded OpenAI-compatible adapters for zero-cost remote inference."""

from __future__ import annotations

import asyncio
import json
import os
import random
import tempfile
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from brainy_core.inference import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    ChatStreamEvent,
    ProviderErrorCode,
    ProviderHealth,
    ProviderModel,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ToolCall,
)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_RETRYABLE_STATUSES = {429, 502, 503, 504}
_MAX_STREAM_BYTES = 2 * 1024 * 1024
# A long file is ~100k characters, but some backends send one SSE event per
# token with a full JSON envelope (~15 bytes of framing per token, measured).
_MAX_LONG_STREAM_BYTES = 16 * 1024 * 1024


class DailyRequestBudget:
    """Content-free UTC-day counter persisted atomically with mode 0600."""

    def __init__(self, path: str | os.PathLike[str], *, provider: str, limit: int) -> None:
        if not provider.strip() or isinstance(limit, bool) or limit < 1:
            raise ValueError("provider and a positive daily limit are required")
        self._path = Path(path).expanduser()
        self._provider = provider
        self._limit = limit
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._read_current()

    def reserve(self) -> bool:
        with self._lock:
            used = self._read_current()
            if used >= self._limit:
                return False
            self._write_current(used + 1)
            return True

    def refund(self) -> None:
        """Give back one unit when the request never reached the upstream."""

        with self._lock:
            used = self._read_current()
            if used > 0:
                self._write_current(used - 1)

    def _read_current(self) -> int:
        today = datetime.now(timezone.utc).date().isoformat()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return 0
        except (OSError, ValueError, TypeError, AttributeError):
            return self._limit
        try:
            entry = data.get(self._provider, {})
            if entry.get("date") != today:
                return 0
            used = entry.get("used", 0)
            if isinstance(used, int) and not isinstance(used, bool) and used >= 0:
                return used
            return self._limit
        except (TypeError, AttributeError):
            return self._limit

    def _write_current(self, used: int) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError, TypeError):
            data = {}
        data[self._provider] = {"date": today, "used": used, "limit": self._limit}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self._path.name}.", dir=self._path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, separators=(",", ":"), sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self._path)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


class MinuteRateBudget:
    """Process-local rolling RPM limiter shared by configured provider routes."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if isinstance(requests_per_minute, bool) or not 1 <= requests_per_minute <= 120:
            raise ValueError("requests_per_minute must be between 1 and 120")
        self._limit = requests_per_minute
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 60:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._limit:
                    self._timestamps.append(now)
                    return
                await self._sleep(max(60 - (now - self._timestamps[0]), 0))


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    max_delay_seconds: float = 2.0


class OpenAICompatibleRemoteProvider:
    """A pinned single-model route with a shared client and one logical-request budget."""

    # OpenAI-style function calling is part of this wire format, so callers may
    # send ``ChatRequest.tools`` here. Whether the routed model honours them is a
    # property of the model, not of this adapter.
    supports_tools = True

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        model: str,
        budget: DailyRequestBudget,
        rate_budget: MinuteRateBudget | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 30,
        context_window: int | None = None,
        max_concurrency: int = 1,
        retry_policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        parsed = urlparse(base_url)
        is_loopback_http = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}
        if (
            (parsed.scheme != "https" and not is_loopback_http)
            or not parsed.netloc
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("remote inference base_url must use HTTPS or loopback HTTP")
        if not provider_name.strip() or not api_key.strip() or not model.strip():
            raise ValueError("provider, API key, and model must be non-empty")
        if not 0 < timeout_seconds <= 120 or max_concurrency not in {1, 2}:
            raise ValueError("remote inference bounds are invalid")
        if retry_policy.max_attempts not in {1, 2, 3}:
            raise ValueError("remote retry attempts must be between 1 and 3")
        self._model = ProviderModel(provider_name, model, False, context_window)
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        self._budget = budget
        self._rate_budget = rate_budget or MinuteRateBudget(20)
        self._client = client
        self._owns_client = client is None
        self._timeout_seconds = float(timeout_seconds)
        self._timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 5.0))
        self._semaphore = asyncio.Semaphore(max_concurrency)
        # Long writes (a whole file) get their own single lane: holding the
        # ordinary slot for minutes would stall every other chat behind one file.
        self._long_semaphore = asyncio.Semaphore(1)
        self._retry = retry_policy
        self._sleep = sleep
        self._jitter = jitter
        self._closed = False

    @property
    def model(self) -> ProviderModel:
        return self._model

    async def chat(self, request: ChatRequest) -> ChatResult:
        self._reserve()
        payload = self._payload(request, stream=False)
        # Waiting out the shared RPM limiter is expected pacing, not request
        # latency, so it must not consume the timeout window or the latency.
        await self._rate_budget.acquire()
        started = time.monotonic()
        try:
            async with asyncio.timeout(self._timeout_seconds):
                async with self._semaphore:
                    response = await self._request_with_retry(payload, stream=False)
        except TimeoutError:
            raise ProviderTimeoutError(self._model.provider) from None
        data = _json_object(response)
        return _chat_result(data, self._model, (time.monotonic() - started) * 1000)

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[ChatStreamEvent]:
        async for event in self._stream(
            request,
            total_seconds=self._timeout_seconds,
            timeout=self._timeout,
            semaphore=self._semaphore,
            max_bytes=_MAX_STREAM_BYTES,
            idle_seconds=None,
        ):
            yield event

    async def stream_long(
        self,
        request: ChatRequest,
        *,
        idle_seconds: float,
        total_seconds: float,
    ) -> AsyncIterator[ChatStreamEvent]:
        """Stream a long answer: fails on ``idle_seconds`` of silence, not on its length.

        The ordinary ``stream_chat`` bounds the whole answer by the request timeout,
        which cuts a long file mid-way while the model is still writing. Here the
        read timeout is the gap between chunks and ``total_seconds`` is only an
        outer bound, and the request runs in its own lane.
        """

        if not 0 < idle_seconds <= total_seconds:
            raise ValueError("idle_seconds must be positive and at most total_seconds")
        async for event in self._stream(
            request,
            total_seconds=total_seconds,
            timeout=httpx.Timeout(idle_seconds, connect=min(idle_seconds, 5.0)),
            semaphore=self._long_semaphore,
            max_bytes=_MAX_LONG_STREAM_BYTES,
            idle_seconds=idle_seconds,
        ):
            yield event

    async def _stream(
        self,
        request: ChatRequest,
        *,
        total_seconds: float,
        timeout: httpx.Timeout,
        semaphore: asyncio.Semaphore,
        max_bytes: int,
        idle_seconds: float | None,
    ) -> AsyncIterator[ChatStreamEvent]:
        self._reserve()
        text_parts: list[str] = []
        tool_parts: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        response_model = self._model.name
        await self._rate_budget.acquire()
        started = time.monotonic()
        try:
            async with asyncio.timeout(total_seconds):
                async with semaphore:
                    response = await self._request_with_retry(
                        self._payload(request, stream=True), stream=True, timeout=timeout
                    )
                    try:
                        size = 0
                        # The idle bound is enforced here, not only by the HTTP read
                        # timeout: only data events count, so SSE keep-alive comments
                        # cannot hold a long write open once the model stops writing.
                        idle = asyncio.timeout(None)
                        loop = asyncio.get_running_loop()
                        async with idle:
                            if idle_seconds is not None:
                                idle.reschedule(loop.time() + idle_seconds)
                            async for line in response.aiter_lines():
                                size += len(line.encode("utf-8")) + 1
                                if size > max_bytes:
                                    raise ProviderResponseError(self._model.provider)
                                if not line or line.startswith(":"):
                                    continue
                                if not line.startswith("data:"):
                                    raise ProviderResponseError(self._model.provider)
                                if idle_seconds is not None:
                                    idle.reschedule(loop.time() + idle_seconds)
                                raw = line[5:].strip()
                                if raw == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(raw)
                                except ValueError:
                                    raise ProviderResponseError(self._model.provider) from None
                                delta, chunk_finish, chunk_model = _stream_fields(chunk)
                                _merge_tool_call_deltas(chunk, tool_parts)
                                response_model = chunk_model or response_model
                                finish_reason = chunk_finish or finish_reason
                                if delta:
                                    text_parts.append(delta)
                                    yield ChatStreamEvent(delta=delta)
                    finally:
                        await response.aclose()
        except TimeoutError:
            raise ProviderTimeoutError(self._model.provider) from None
        text = "".join(text_parts).strip()
        tool_calls = _finish_tool_calls(tool_parts)
        if not text and not tool_calls:
            raise ProviderResponseError(self._model.provider)
        yield ChatStreamEvent(
            result=ChatResult(
                text=text,
                model=ProviderModel(
                    self._model.provider,
                    response_model,
                    False,
                    self._model.context_window,
                ),
                latency_ms=(time.monotonic() - started) * 1000,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
            )
        )

    async def health(self) -> ProviderHealth:
        started = time.monotonic()
        try:
            response = await self._client_or_create().get(
                f"{self._base_url}/models",
                headers=self._headers,
                timeout=self._timeout,
                follow_redirects=False,
            )
            _raise_status(self._model.provider, response)
            payload = _json_object(response)
            entries = payload.get("data")
            if not isinstance(entries, list):
                raise ProviderResponseError(self._model.provider)
            names = {entry.get("id") for entry in entries if isinstance(entry, Mapping)}
            available = self._model.name in names
            return ProviderHealth(
                self._model,
                available,
                (time.monotonic() - started) * 1000,
                None if available else ProviderErrorCode.MODEL_UNAVAILABLE,
            )
        except Exception:
            return ProviderHealth(
                self._model,
                False,
                (time.monotonic() - started) * 1000,
                ProviderErrorCode.UNAVAILABLE,
            )

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def _reserve(self) -> None:
        if not self._budget.reserve():
            raise ProviderUnavailableError(self._model.provider, 429)

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model.name,
            "messages": [_message_payload(message) for message in request.messages],
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "stream": stream,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.parameters),
                    },
                }
                for tool in request.tools
            ]
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def _request_with_retry(
        self, payload: Mapping[str, Any], *, stream: bool, timeout: httpx.Timeout | None = None
    ) -> httpx.Response:
        for attempt in range(self._retry.max_attempts):
            try:
                client = self._client_or_create()
                request = client.build_request(
                    "POST",
                    f"{self._base_url}/chat/completions",
                    headers=self._headers,
                    json=payload,
                    timeout=timeout or self._timeout,
                )
                response = await client.send(
                    request,
                    stream=stream,
                    follow_redirects=False,
                )
            except httpx.ConnectTimeout:
                if attempt + 1 >= self._retry.max_attempts:
                    raise ProviderTimeoutError(self._model.provider) from None
                await self._sleep(self._retry_delay(None, attempt))
                continue
            except httpx.TimeoutException:
                raise ProviderTimeoutError(self._model.provider) from None
            except httpx.RequestError:
                raise ProviderUnavailableError(self._model.provider) from None
            if response.status_code not in _RETRYABLE_STATUSES:
                try:
                    _raise_status(self._model.provider, response)
                except Exception:
                    await response.aclose()
                    raise
                return response
            if attempt + 1 >= self._retry.max_attempts:
                await response.aclose()
                raise ProviderUnavailableError(self._model.provider, response.status_code)
            await response.aclose()
            await self._sleep(self._retry_delay(response, attempt))
        raise ProviderUnavailableError(self._model.provider)

    def _retry_delay(self, response: httpx.Response | None, attempt: int) -> float:
        if response is not None:
            value = response.headers.get("Retry-After")
            try:
                if value is not None:
                    return min(max(float(value), 0.0), self._retry.max_delay_seconds)
            except ValueError:
                pass
        cap = min(0.25 * (2**attempt), self._retry.max_delay_seconds)
        return self._jitter(0.0, cap)

    def _client_or_create(self) -> httpx.AsyncClient:
        if self._closed:
            raise RuntimeError("provider is closed")
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client


def _raise_status(provider: str, response: httpx.Response) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return
    if status in {400, 401, 403, 404, 409, 422}:
        raise ProviderRequestError(provider, status)
    if status == 429 or status >= 500:
        raise ProviderUnavailableError(provider, status)
    raise ProviderResponseError(provider, status)


def _json_object(response: httpx.Response) -> Mapping[str, Any]:
    if len(response.content) > _MAX_STREAM_BYTES:
        raise ProviderResponseError("remote")
    try:
        data = response.json()
    except ValueError:
        raise ProviderResponseError("remote") from None
    if not isinstance(data, Mapping):
        raise ProviderResponseError("remote")
    return data


def _chat_result(data: Mapping[str, Any], model: ProviderModel, latency_ms: float) -> ChatResult:
    try:
        choice = data["choices"][0]
        message = choice["message"]
        # ``content`` is null when the model only asks for tool calls.
        text = (message.get("content") or "").strip()
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise ProviderResponseError(model.provider) from None
    if not text and not tool_calls:
        raise ProviderResponseError(model.provider)
    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    response_model = data.get("model", model.name)
    if not isinstance(response_model, str) or not response_model:
        raise ProviderResponseError(model.provider)
    return ChatResult(
        text=text,
        model=ProviderModel(model.provider, response_model, False, model.context_window),
        latency_ms=latency_ms,
        finish_reason=choice.get("finish_reason") if isinstance(choice, Mapping) else None,
        input_tokens=usage.get("prompt_tokens") if isinstance(usage, Mapping) else None,
        output_tokens=usage.get("completion_tokens") if isinstance(usage, Mapping) else None,
        tool_calls=tool_calls,
    )


def _message_payload(message: ChatMessage) -> dict[str, Any]:
    """Render one ``ChatMessage`` in the OpenAI chat-completions wire format."""

    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    return payload


def _parse_tool_calls(raw: object) -> tuple[ToolCall, ...]:
    """Normalize a non-streamed ``message.tool_calls`` list; raise ValueError if malformed."""

    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("tool_calls must be a list")
    calls: list[ToolCall] = []
    for index, item in enumerate(raw):
        function = item.get("function") if isinstance(item, Mapping) else None
        if not isinstance(function, Mapping):
            raise ValueError("tool call without a function")
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool call without a name")
        arguments = function.get("arguments")
        if arguments is None or arguments == "":
            arguments = "{}"
        elif not isinstance(arguments, str):
            # A few OpenAI-compatible backends return the arguments already decoded.
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id = item.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            call_id = f"call_{index}"
        calls.append(ToolCall(id=call_id, name=name.strip(), arguments=arguments))
    return tuple(calls)


def _merge_tool_call_deltas(data: object, parts: dict[int, dict[str, str]]) -> None:
    """Accumulate streamed tool-call fragments by their ``index``.

    The name and id arrive once; ``arguments`` arrives as JSON text split over
    many chunks. Malformed fragments are skipped: a call that never gets a name
    is dropped when the stream ends.
    """

    choices = data.get("choices") if isinstance(data, Mapping) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return
    delta = choices[0].get("delta")
    raw = delta.get("tool_calls") if isinstance(delta, Mapping) else None
    if not isinstance(raw, list):
        return
    for position, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            index = position
        slot = parts.setdefault(index, {"id": "", "name": "", "arguments": ""})
        call_id = item.get("id")
        if isinstance(call_id, str) and call_id.strip():
            slot["id"] = call_id
        function = item.get("function")
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        if isinstance(name, str):
            slot["name"] += name
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            slot["arguments"] += arguments


def _finish_tool_calls(parts: Mapping[int, Mapping[str, str]]) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    for index in sorted(parts):
        slot = parts[index]
        name = slot["name"].strip()
        if not name:
            continue
        calls.append(
            ToolCall(
                id=slot["id"] or f"call_{index}",
                name=name,
                arguments=slot["arguments"] or "{}",
            )
        )
    return tuple(calls)


def _stream_fields(data: object) -> tuple[str, str | None, str | None]:
    if not isinstance(data, Mapping):
        raise ProviderResponseError("remote")
    if data.get("choices") == []:
        # Final usage chunk from ``stream_options.include_usage`` carries no choices.
        response_model = data.get("model")
        return "", None, response_model if isinstance(response_model, str) else None
    try:
        choice = data["choices"][0]
        delta = choice.get("delta", {}).get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ProviderResponseError("remote") from None
    if not isinstance(delta, str):
        raise ProviderResponseError("remote")
    finish = choice.get("finish_reason") if isinstance(choice, Mapping) else None
    response_model = data.get("model")
    return (
        delta,
        finish if isinstance(finish, str) else None,
        response_model if isinstance(response_model, str) else None,
    )
