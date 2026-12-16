"""One model call, one or two tools, artefacts collected for the caller.

The drawing tool and the file tool are two faces of the same loop: the model
reads the message, may call a tool with a small output budget, reads the result
and answers. Keeping one loop means a message costs one model call whether the
model draws, writes a file or just talks.

A tool never returns anything the user typed or anything upstream produced,
other than a fixed sentence; the artefact itself (a picture, a file) travels to
the caller as bytes and is delivered to the chat that asked for it. The model
therefore cannot choose the recipient, and cannot copy one user's file into
another user's chat.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from brainy_core.inference import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    ChatStreamEvent,
    InferenceProvider,
    ProviderError,
    ProviderResponseError,
    ToolCall,
    ToolSpec,
)

MAX_TOOL_STEPS = 2
# A reasoning model can spend a few hundred tokens thinking before it writes the
# tool call. With too small a cap the answer arrives empty with finish_reason
# 'length' and the tool is never used; 800 was measured to be too small. The
# first step is also where a long answer is written (a letter, a translation),
# and 1400 cut one in a live test, so it gets the room of the plain chat.
MAX_TOOL_OUTPUT_TOKENS = 4096
MAX_TOOL_OUTPUT_TOKENS_RETRY = 8000
# The file writer's own call. 8000 was too small: a reasoning model spent 5.7k
# of it thinking and the file came out cut (call_logs 2026-12-12). 32k leaves
# ~25k for the file itself (~80k characters of Cyrillic) and fits the 64k
# output ceiling of the brainy-fast combo.
MAX_FILE_OUTPUT_TOKENS = 32_768
TOOL_DEADLINE_SECONDS = 60.0


@dataclass
class AgentArtifacts:
    """What a tool produced for the caller. Never put these into the prompt."""

    images: list = field(default_factory=list)
    files: list = field(default_factory=list)
    # Things a tool put in front of the user by itself (a reminder card): the
    # turn is not empty even when the model's closing sentence is.
    cards: list = field(default_factory=list)

    @property
    def any(self) -> bool:
        return bool(self.images or self.files or self.cards)


ToolHandler = Callable[
    [Mapping[str, object], AgentArtifacts, Callable[[], None] | None], Awaitable[str]
]


@dataclass(frozen=True)
class AgentTool:
    """One callable tool: its schema, and what to run when the model calls it.

    ``handler`` receives already-parsed arguments, the artefact bag and a
    progress callback. It must return the text the model reads back, and must
    never raise for a user-visible reason - a failure becomes a fixed sentence.
    """

    spec: ToolSpec
    handler: ToolHandler


@dataclass(frozen=True)
class AgentReply:
    text: str
    images: tuple = ()
    files: tuple = ()
    model_name: str = ""
    latency_ms: float = 0.0
    tool_calls: int = 0
    # The model stopped at the output cap: the text is cut mid-way.
    truncated: bool = False
    # Cards a tool showed the user itself (a reminder to confirm).
    cards: int = 0


def parse_arguments(call: ToolCall, required: Sequence[str]) -> tuple[dict[str, object], str]:
    """Return ``(arguments, "")`` or ``({}, error sentence)`` for the model."""

    try:
        arguments = json.loads(call.arguments or "{}")
    except ValueError:
        return {}, "error: the tool arguments were not valid JSON."
    if not isinstance(arguments, dict):
        return {}, "error: the tool arguments must be a JSON object."
    missing = [name for name in required if not isinstance(arguments.get(name), str)]
    if missing:
        return {}, f"error: {', '.join(missing)} must be non-empty text."
    return arguments, ""


class ToolAgent:
    """Answer one message, letting the model call any of its tools a bounded number of times."""

    def __init__(
        self,
        provider: InferenceProvider,
        tools: Sequence[AgentTool],
        *,
        system_prompt: Callable[[str], str],
        max_steps: int = MAX_TOOL_STEPS,
        max_output_tokens: int = MAX_TOOL_OUTPUT_TOKENS,
        retry_output_tokens: int = MAX_TOOL_OUTPUT_TOKENS_RETRY,
        deadline_seconds: float = TOOL_DEADLINE_SECONDS,
        llm_gate: asyncio.Semaphore | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least one")
        # An empty tool list is allowed: it is how a caller says "answer without
        # tools" while keeping the same loop, prompt and retry behaviour.
        self._provider = provider
        self._tools = tuple(tools)
        self._specs = tuple(tool.spec for tool in self._tools)
        self._system_prompt = system_prompt
        # Held only while the model is generating, never while a tool runs.
        self._gate = llm_gate
        self._max_steps = max_steps
        self._max_output_tokens = max_output_tokens
        self._retry_output_tokens = retry_output_tokens
        self._deadline = deadline_seconds

    async def run(
        self,
        query: str,
        language: str,
        *,
        history: Sequence[ChatMessage] = (),
        user_message: ChatMessage | None = None,
        system_suffix: str = "",
        artifacts: AgentArtifacts | None = None,
        on_progress: Callable[[], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> AgentReply:
        """Answer ``query``; raises ``ProviderError`` so the caller can fall back."""

        bag = artifacts if artifacts is not None else AgentArtifacts()
        system_prompt = self._system_prompt(language)
        if system_suffix:
            system_prompt = f"{system_prompt} {system_suffix}"
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            *history,
            # The caller may hand over a turn that already carries a photo or a
            # document; replacing it with the bare question would drop the file.
            user_message or ChatMessage(role="user", content=query),
        ]
        started = asyncio.get_running_loop().time()
        calls = 0
        for _ in range(self._max_steps):
            try:
                result = await self._complete(messages, on_text, self._max_output_tokens)
                if (
                    result.finish_reason == "length"
                    and not result.text.strip()
                    and not result.tool_calls
                ):
                    # The budget went into thinking. One retry with room beats
                    # answering with nothing on a request the model did handle.
                    result = await self._complete(messages, on_text, self._retry_output_tokens)
            except (ProviderError, TimeoutError):
                # An empty, failed or timed-out closing call after a tool already
                # produced something (a picture, a file, a task card) must not
                # throw that away: the caller would answer again without tools
                # and contradict what the user already sees.
                if not bag.any:
                    raise
                # Only the closing sentence came back empty (a live gemma4:e2b did
                # this after every picture): the artefacts are handed over below.
                break
            if not result.tool_calls:
                text = result.text.strip()
                if not text and not bag.any:
                    raise ProviderResponseError(result.model.provider)
                return AgentReply(
                    text=text,
                    images=tuple(bag.images),
                    files=tuple(bag.files),
                    model_name=result.model.name,
                    latency_ms=(asyncio.get_running_loop().time() - started) * 1000,
                    tool_calls=calls,
                    truncated=result.finish_reason == "length",
                    cards=len(bag.cards),
                )
            messages.append(
                ChatMessage(role="assistant", content=result.text, tool_calls=result.tool_calls)
            )
            for call in result.tool_calls:
                calls += 1
                output = await self._run_tool(call, bag, on_progress)
                messages.append(ChatMessage(role="tool", content=output, tool_call_id=call.id))
        if bag.any:
            # The model kept asking for a tool and never wrote a sentence, but the
            # artefacts exist and cost quota: hand them over rather than throw
            # them away with the missing text.
            return AgentReply(
                text="",
                images=tuple(bag.images),
                files=tuple(bag.files),
                model_name=self._provider.model.name,
                latency_ms=(asyncio.get_running_loop().time() - started) * 1000,
                tool_calls=calls,
                cards=len(bag.cards),
            )
        # The model asked for a tool on every allowed step and never answered.
        raise ProviderResponseError(self._provider.model.provider)

    async def _run_tool(
        self, call: ToolCall, bag: AgentArtifacts, on_progress: Callable[[], None] | None
    ) -> str:
        for tool in self._tools:
            if tool.spec.name == call.name:
                return await self._invoke(tool, call, bag, on_progress)
        return f"error: unknown tool. Available tools: {', '.join(s.name for s in self._specs)}."

    async def _invoke(
        self,
        tool: AgentTool,
        call: ToolCall,
        bag: AgentArtifacts,
        on_progress: Callable[[], None] | None,
    ) -> str:
        arguments, error = parse_arguments(call, ())
        if error:
            return error
        try:
            return await tool.handler(arguments, bag, on_progress)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A handler bug must cost the tool, never the whole reply.
            return "error: the tool failed."

    async def _complete(
        self,
        messages: Sequence[ChatMessage],
        on_text: Callable[[str], None] | None,
        max_output_tokens: int,
    ) -> ChatResult:
        """One model call, streamed so the user sees the answer as it grows.

        Streaming the drawing turn was avoided once for fear of 499s; a probe of
        24 requests showed streamed and plain requests failing about equally, so
        the preview is worth it. A stream that breaks mid-way costs nothing: the
        caller falls back to the plain path.
        """

        request = ChatRequest(
            messages=tuple(messages),
            max_output_tokens=max_output_tokens,
            temperature=0.3,
            tools=self._specs,
        )
        gate = self._gate if self._gate is not None else contextlib.nullcontext()
        async with gate:
            async with asyncio.timeout(self._deadline):
                stream_chat = getattr(self._provider, "stream_chat", None)
                if not callable(stream_chat):
                    result = await self._provider.chat(request)
                else:
                    result = None
                    text = ""
                    stream = cast(AsyncIterator[ChatStreamEvent], stream_chat(request))
                    async for event in stream:
                        if event.delta:
                            text += event.delta
                            if on_text is not None:
                                on_text(text)
                        elif event.result is not None:
                            result = event.result
                    if result is None:
                        raise ProviderResponseError(self._provider.model.provider)
        if on_text is not None and result.text and not result.tool_calls:
            on_text(result.text)
        return result


__all__ = [
    "AgentArtifacts",
    "AgentReply",
    "AgentTool",
    "MAX_FILE_OUTPUT_TOKENS",
    "MAX_TOOL_OUTPUT_TOKENS",
    "MAX_TOOL_OUTPUT_TOKENS_RETRY",
    "MAX_TOOL_STEPS",
    "ToolAgent",
    "parse_arguments",
]
