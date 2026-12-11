"""Drawing a picture as a tool the model calls, not as a command the user types.

The model gets one tool and decides itself whether the message asks for a
picture. The bot never guesses from keywords, so "нарисуй лису" and "what does
a fox look like" are told apart by the same model that answers everything else.

This module is the image face of ``brainy_core.tool_agent``: the loop, the retry
and the artefact bag live there, so a message that draws, a message that writes
a file and a message that only talks all cost one model call.

Budgets are the caller's: the generator holds the shared daily ceiling and the
handler holds the per-person allowance. This module only enforces the loop
bounds, so a model that keeps calling the tool cannot spend without limit.

The picture never travels through the model. It is returned to the caller as
bytes and sent to the chat that asked for it; the tool result the model sees says
only that a picture was produced, never what is in it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from brainy_core.images import REASON_LIMIT, GeneratedImage, ImageError
from brainy_core.inference import ChatMessage, InferenceProvider, ToolSpec
from brainy_core.persona import DEFAULT_PERSONA, with_persona
from brainy_core.tool_agent import (
    MAX_TOOL_OUTPUT_TOKENS,
    MAX_TOOL_STEPS,
    AgentArtifacts,
    AgentTool,
    ToolAgent,
)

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

MAX_IMAGES_PER_REPLY = 2
MAX_PROMPT_CHARS = 1000
TOOL_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class ImageReply:
    text: str
    images: tuple[GeneratedImage, ...] = ()
    model_name: str = ""
    latency_ms: float = 0.0
    tool_calls: int = 0


def image_system_prompt(language: str, persona: str = DEFAULT_PERSONA) -> str:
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


def image_agent_tool(
    generate: Callable[[str], Awaitable[GeneratedImage]],
    *,
    allow_images: bool = True,
    tool_timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
) -> AgentTool:
    """Wrap the generator as a tool the shared agent loop can call."""

    async def handler(
        arguments: Mapping[str, object],
        artifacts: AgentArtifacts,
        on_progress: Callable[[], None] | None,
    ) -> str:
        if not allow_images or len(artifacts.images) >= MAX_IMAGES_PER_REPLY:
            return _RESULT_LIMITED
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return _BAD_ARGUMENTS
        prompt = " ".join(prompt.split())[:MAX_PROMPT_CHARS]
        if on_progress is not None:
            on_progress()
        try:
            image = await asyncio.wait_for(generate(prompt), timeout=tool_timeout_seconds)
        except ImageError as exc:
            # The reason never reaches the user or the model: both get a fixed string.
            return _RESULT_LIMITED if exc.reason == REASON_LIMIT else _RESULT_FAILED
        except Exception:
            return _RESULT_FAILED
        artifacts.images.append(image)
        return _RESULT_OK

    return AgentTool(spec=IMAGE_TOOL, handler=handler)


def _system_prompt(language: str, persona: str, allow_images: bool) -> str:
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
    return image_system_prompt(language, persona)


class ImageToolAgent:
    """Answer one message, letting the model call ``generate_image`` a bounded number of times."""

    def __init__(
        self,
        provider: InferenceProvider,
        generate: Callable[[str], Awaitable[GeneratedImage]],
        *,
        max_steps: int = MAX_TOOL_STEPS,
        tool_timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
        max_output_tokens: int = MAX_TOOL_OUTPUT_TOKENS,
        llm_gate: asyncio.Semaphore | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least one")
        self._provider = provider
        # Held only while the model is generating, never while a picture is.
        self._llm_gate = llm_gate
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

        tools = (
            [
                image_agent_tool(
                    self._generate,
                    allow_images=allow_images,
                    tool_timeout_seconds=self._tool_timeout,
                )
            ]
            if allow_images
            else []
        )
        agent = ToolAgent(
            self._provider,
            tools,
            system_prompt=lambda lang: _system_prompt(lang, persona, allow_images),
            max_steps=self._max_steps,
            max_output_tokens=self._max_output_tokens,
            llm_gate=self._llm_gate,
        )
        reply = await agent.run(
            query,
            language,
            history=history,
            user_message=user_message,
            system_suffix=system_suffix,
            on_progress=on_progress,
            on_text=on_text,
        )
        return ImageReply(
            text=reply.text,
            images=tuple(reply.images),
            model_name=reply.model_name,
            latency_ms=reply.latency_ms,
            tool_calls=reply.tool_calls,
        )


__all__ = [
    "IMAGE_TOOL",
    "MAX_IMAGES_PER_REPLY",
    "TOOL_GENERATE_IMAGE",
    "ImageReply",
    "ImageToolAgent",
    "image_agent_tool",
    "image_system_prompt",
]
