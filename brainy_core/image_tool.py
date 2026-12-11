"""Drawing a picture as a tool the model calls, not as a command the user types.

The model gets one tool and decides itself whether the message asks for a
picture. The bot never guesses from keywords, so "нарисуй лису" and "what does
a fox look like" are told apart by the same model that answers everything else.

Budgets are the caller's: the generator holds the shared daily ceiling and the
handler holds the per-person allowance. This module only enforces the loop
bounds, so a model that keeps calling the tool cannot spend without limit.

The picture never travels through the model. It is returned to the caller as
bytes and sent to the chat that asked for it; the tool result the model sees says
only that a picture was produced, never what is in it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from brainy_core.images import REASON_LIMIT, GeneratedImage, ImageError
from brainy_core.inference import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    InferenceProvider,
    ProviderResponseError,
    ToolCall,
    ToolSpec,
)
from brainy_core.persona import DEFAULT_PERSONA, with_persona

TOOL_GENERATE_IMAGE = "generate_image"

IMAGE_TOOL: ToolSpec = ToolSpec(
    name=TOOL_GENERATE_IMAGE,
    description=(
        "Draw one picture and send it to the user as a photo. Call this when the user asks "
        "you to draw, paint, generate or imagine an image, illustration, logo or photo. Do "
        "not call it to describe an existing picture, to explain how to draw, or for a "
        "diagram that text can convey."
    ),
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "The picture to draw: subject, style, lighting, colours. Write it in "
                    "English for the best result, even when the user writes in another language."
                ),
            }
        },
        "required": ["prompt"],
    },
)

_RESULT_OK = (
    "The picture was generated and is being delivered to the user as a photo. "
    "Do not describe it in detail and do not repeat the prompt; reply with one short sentence."
)
_RESULT_FAILED = (
    "error: the picture could not be generated. Tell the user briefly that it did not work "
    "and offer to try a different description."
)
_RESULT_LIMITED = (
    "error: the picture allowance is used up. Tell the user briefly that pictures are not "
    "available right now and answer the rest of the request without one."
)
_BAD_ARGUMENTS = "error: 'prompt' must be non-empty text."

MAX_TOOL_STEPS = 2
MAX_IMAGES_PER_REPLY = 2
MAX_PROMPT_CHARS = 1000
# A reasoning model can spend a few hundred tokens thinking before it writes the
# tool call. With too small a cap the answer arrives empty with finish_reason
# 'length' and the picture is never drawn; 800 was measured to be too small.
MAX_OUTPUT_TOKENS = 1400
MAX_OUTPUT_TOKENS_RETRY = 2600


@dataclass(frozen=True)
class ImageReply:
    text: str
    images: tuple[GeneratedImage, ...] = ()
    model_name: str = ""
    latency_ms: float = 0.0
    tool_calls: int = 0


class ImageToolAgent:
    """Answer one message, letting the model call ``generate_image`` a bounded number of times."""

    def __init__(
        self,
        provider: InferenceProvider,
        generate: Callable[[str], Awaitable[GeneratedImage]],
        *,
        max_steps: int = MAX_TOOL_STEPS,
        tool_timeout_seconds: float = 120.0,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        llm_gate: asyncio.Semaphore | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least one")
        self._provider = provider
        # Held only while the model is generating, never while a picture is.
        self._gate = llm_gate
        self._generate = generate
        self._max_steps = max_steps
        self._tool_timeout = tool_timeout_seconds
        self._max_output_tokens = max_output_tokens

    async def run(
        self,
        query: str,
        language: str,
        *,
        persona: str = DEFAULT_PERSONA,
        history: Sequence[ChatMessage] = (),
        user_message: ChatMessage | None = None,
        system_suffix: str = "",
        allow_images: bool = True,
        on_progress: Callable[[], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> ImageReply:
        """Answer ``query``; ``allow_images`` False leaves the tool out entirely.

        Raises ``ProviderError`` when the provider fails, so the caller can fall
        back to the plain answer path.
        """

        tools = (IMAGE_TOOL,) if allow_images else ()
        system_prompt = self._system_prompt(language, persona, allow_images)
        if system_suffix:
            system_prompt = f"{system_prompt} {system_suffix}"
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            *history,
            # The caller may hand over a turn that already carries a photo or a
            # document; replacing it with the bare question would drop the file.
            user_message or ChatMessage(role="user", content=query),
        ]
        images: list[GeneratedImage] = []
        started = time.monotonic()
        calls = 0
        for _ in range(self._max_steps):
            result = await self._complete(messages, tools, on_text, self._max_output_tokens)
            if (
                result.finish_reason == "length"
                and not result.text.strip()
                and not result.tool_calls
            ):
                # The budget went into thinking. One retry with room beats
                # answering with nothing on a request the model did handle.
                result = await self._complete(messages, tools, on_text, MAX_OUTPUT_TOKENS_RETRY)
            if not result.tool_calls:
                text = result.text.strip()
                if not text:
                    raise ProviderResponseError(result.model.provider)
                return ImageReply(
                    text=text,
                    images=tuple(images),
                    model_name=result.model.name,
                    latency_ms=(time.monotonic() - started) * 1000,
                    tool_calls=calls,
                )
            messages.append(
                ChatMessage(role="assistant", content=result.text, tool_calls=result.tool_calls)
            )
            for call in result.tool_calls:
                calls += 1
                output = await self._run_tool(call, images, allow_images, on_progress)
                messages.append(ChatMessage(role="tool", content=output, tool_call_id=call.id))
        if images:
            # The model kept asking to draw and never wrote a sentence, but the
            # pictures exist and cost quota: hand them over rather than throw
            # them away with the missing text.
            return ImageReply(
                text="",
                images=tuple(images),
                model_name=self._provider.model.name,
                latency_ms=(time.monotonic() - started) * 1000,
                tool_calls=calls,
            )
        # The model asked for a tool on every allowed step and never answered.
        raise ProviderResponseError(self._provider.model.provider)

    def _system_prompt(self, language: str, persona: str, allow_images: bool) -> str:
        if not allow_images:
            return with_persona(
                "You are Brainy, a fast and helpful multilingual Telegram assistant. "
                "Answer the user's request directly and accurately, and say plainly if you do "
                "not know something. "
                f"Reply in the language identified by code '{language}', unless the user "
                "explicitly asks for another language. Keep the answer concise unless detail "
                "is necessary.",
                persona,
            )
        return with_persona(
            "You are Brainy, a fast and helpful multilingual Telegram assistant with one tool, "
            "generate_image, that draws a picture and sends it to the user as a photo. Call it "
            "only when the user asks you to draw or generate a picture; for every other "
            "request answer directly without it. When you call it, describe the picture fully "
            "in English: subject, style, colours, lighting. After the picture is delivered, "
            "reply with one short sentence - do not describe the image back to the user and do "
            "not paste the prompt. "
            f"Reply in the language identified by code '{language}', unless the user "
            "explicitly asks for another language. Keep the answer concise unless detail is "
            "necessary.",
            persona,
        )

    async def _complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        on_text: Callable[[str], None] | None,
        max_output_tokens: int,
    ) -> ChatResult:
        # Deliberately not streamed. Streaming works most of the time (a probe
        # saw streamed tool calls arrive as fragments), but the free combo also
        # failed on roughly half of identical requests, in both modes, and a
        # streamed failure can also arrive as one 499 client_disconnected with
        # nothing in it. A tool reply is short, so the preview buys little and
        # every extra failure mode costs the picture.
        request = ChatRequest(
            messages=tuple(messages),
            max_output_tokens=max_output_tokens,
            temperature=0.3,
            tools=tuple(tools),
        )
        gate = self._gate if self._gate is not None else contextlib.nullcontext()
        async with gate:
            result = await self._provider.chat(request)
        if on_text is not None and result.text:
            on_text(result.text)
        return result

    async def _run_tool(
        self,
        call: ToolCall,
        images: list[GeneratedImage],
        allow_images: bool,
        on_progress: Callable[[], None] | None,
    ) -> str:
        if call.name != TOOL_GENERATE_IMAGE:
            return f"error: unknown tool. Available tools: {TOOL_GENERATE_IMAGE}."
        if not allow_images or len(images) >= MAX_IMAGES_PER_REPLY:
            return _RESULT_LIMITED
        try:
            arguments = json.loads(call.arguments or "{}")
        except ValueError:
            return "error: the tool arguments were not valid JSON."
        if not isinstance(arguments, dict):
            return "error: the tool arguments must be a JSON object."
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _BAD_ARGUMENTS
        prompt = " ".join(prompt.split())[:MAX_PROMPT_CHARS]
        if on_progress is not None:
            on_progress()
        try:
            image = await asyncio.wait_for(self._generate(prompt), timeout=self._tool_timeout)
        except ImageError as exc:
            # The reason never reaches the user or the model: both get a fixed string.
            return _RESULT_LIMITED if exc.reason == REASON_LIMIT else _RESULT_FAILED
        except Exception:
            return _RESULT_FAILED
        images.append(image)
        return _RESULT_OK


__all__ = [
    "IMAGE_TOOL",
    "MAX_IMAGES_PER_REPLY",
    "TOOL_GENERATE_IMAGE",
    "ImageReply",
    "ImageToolAgent",
]
