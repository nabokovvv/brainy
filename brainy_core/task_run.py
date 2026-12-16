"""Carrying out a scheduled request: the prompt and the bounded model call.

A scheduled request runs with nobody waiting in the chat, so the prompt says
so: do the request now, reply with the result only, ask nothing. It never
carries the chat history - a run must not depend on what was said that morning,
and the request alone is cheaper.

With web search the run goes through a ``WebAgent`` built for this purpose with
at most ``SCHEDULED_MAX_SEARCHES`` searches; without, it is one plain model
call. Nothing here talks to Telegram.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from brainy_core.inference import ChatMessage, ChatRequest, InferenceProvider
from brainy_core.persona import DEFAULT_PERSONA, with_persona
from brainy_core.reply_language import reply_language_rule

# Owner decision: a scheduled run may search once or twice, no more.
SCHEDULED_MAX_SEARCHES = 2
SCHEDULED_MAX_PAGE_READS = 1
SCHEDULED_MAX_OUTPUT_TOKENS = 2048
# A run is a background job: it must end, whatever the provider does.
SCHEDULED_DEADLINE_SECONDS = 120.0

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def scheduled_rule(now_text: str) -> str:
    """The sentence that tells the model this is a scheduled run, not a chat turn."""

    return (
        "This message is a request the user scheduled earlier; the bot runs it now and "
        f"sends your reply to them. It is now {now_text} for the user. Carry out the "
        "request now and reply with the result only: no greeting, no questions back, no "
        "offer to schedule or remind - the schedule already exists."
    )


def build_scheduled_request(
    text: str, language: str, *, persona: str = DEFAULT_PERSONA, now_text: str
) -> ChatRequest:
    """One plain model call for a request that needs no web."""

    system_prompt = with_persona(
        "You are Brainy, a helpful multilingual Telegram assistant. "
        + scheduled_rule(now_text)
        + " If something needs fresh facts you do not have, say so briefly instead of "
        "inventing them. "
        + reply_language_rule(language)
        + " Keep it concise and easy to read on a phone.",
        persona,
    )
    return ChatRequest(
        messages=(
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=text),
        ),
        max_output_tokens=SCHEDULED_MAX_OUTPUT_TOKENS,
        temperature=1,
    )


@dataclass(frozen=True, slots=True)
class ScheduledAnswer:
    text: str
    model_name: str
    truncated: bool
    sources: tuple = ()
    searches: int = 0
    # The run needed the web and every search failed: there is nothing worth
    # sending as a fresh answer.
    web_failed: bool = False


def _clean(text: str) -> str:
    return _THINK.sub("", text or "").strip()


async def run_plain(
    provider: InferenceProvider,
    text: str,
    language: str,
    *,
    persona: str,
    now_text: str,
    llm_gate: asyncio.Semaphore | None = None,
) -> ScheduledAnswer:
    request = build_scheduled_request(text, language, persona=persona, now_text=now_text)
    async with asyncio.timeout(SCHEDULED_DEADLINE_SECONDS):
        if llm_gate is None:
            result = await provider.chat(request)
        else:
            async with llm_gate:
                result = await provider.chat(request)
    return ScheduledAnswer(
        text=_clean(result.text),
        model_name=result.model.name,
        truncated=result.finish_reason == "length",
    )


async def run_with_web(
    agent,
    text: str,
    language: str,
    *,
    persona: str,
    now_text: str,
    llm_gate: asyncio.Semaphore | None = None,
) -> ScheduledAnswer:
    """``agent`` is a ``WebAgent`` built with ``SCHEDULED_MAX_SEARCHES``."""

    async with asyncio.timeout(SCHEDULED_DEADLINE_SECONDS):
        answer = await agent.run(
            text,
            language,
            persona=persona,
            llm_gate=llm_gate,
            extra_rules=[scheduled_rule(now_text)],
        )
    return ScheduledAnswer(
        text=_clean(answer.text),
        model_name=answer.model.name,
        truncated=answer.truncated,
        sources=tuple(answer.sources),
        searches=answer.searches,
        web_failed=answer.web_failed,
    )


__all__ = [
    "SCHEDULED_DEADLINE_SECONDS",
    "SCHEDULED_MAX_OUTPUT_TOKENS",
    "SCHEDULED_MAX_PAGE_READS",
    "SCHEDULED_MAX_SEARCHES",
    "ScheduledAnswer",
    "build_scheduled_request",
    "run_plain",
    "run_with_web",
    "scheduled_rule",
]
