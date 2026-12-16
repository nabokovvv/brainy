"""Provider-neutral application use cases."""

from __future__ import annotations

from collections.abc import Sequence

from brainy_core.documents import ExtractedDocument
from brainy_core.inference import ChatMessage, ChatRequest, ToolSpec
from brainy_core import prompts
from brainy_core.persona import DEFAULT_PERSONA, with_persona
from brainy_core.reply_language import reply_language_rule

# Reasoning models spend this budget thinking before they write anything, so a
# small cap turns into an empty answer with finish_reason=length. A live test
# cut a translation of eight paragraphs at 1600 (900 of them were thinking), so
# the cap leaves room for a long text; a model only spends what it writes.
FAST_MAX_OUTPUT_TOKENS = 4096


def document_note() -> str:
    """Document text is untrusted input: the system prompt says what it is first."""

    return prompts.text("shared.documents")


def build_fast_chat_request(
    query: str,
    language: str,
    *,
    persona: str = DEFAULT_PERSONA,
    history: Sequence[ChatMessage] = (),
    max_output_tokens: int = FAST_MAX_OUTPUT_TOKENS,
    images: Sequence[str] = (),
    documents: Sequence[ExtractedDocument] = (),
    tools: Sequence[ToolSpec] = (),
    tools_failed: bool = False,
    free_plan: bool = False,
) -> ChatRequest:
    """Build the direct local-chat request without routing or provider work.

    ``history`` is a sequence of prior user/assistant turns (whole messages,
    never split) appended after the system prompt and before the current user
    turn. Callers are responsible for bounding its size (see
    ``brainy_core.memory``). ``images`` are base64-encoded image bytes attached
    to the current user turn only - history turns never carry images forward,
    keeping repeated round-trips bounded. ``tools_failed`` is set for a user who
    has the tools when they did not work for this reply: the prompt then says so
    instead of "you cannot set reminders", which is only true on the free plan.
    ``free_plan`` (no access) adds what free mode does and what a code opens.
    ``documents`` are already-extracted,
    bounded documents placed after the question in the same turn. ``tools``
    offers the drawing tool on the same request, so a message that carries a
    document or a photo is still answered with the attachment in view.
    """

    key = "paid.chat_tools_failed" if tools_failed else "free.chat"
    system_prompt = prompts.render(key, language_rule=reply_language_rule(language))
    if free_plan:
        system_prompt = f"{system_prompt} {prompts.text('free.about')}"
    if documents:
        system_prompt = f"{system_prompt} {document_note()}"
    system_prompt = with_persona(system_prompt, persona)
    return ChatRequest(
        messages=(
            ChatMessage(role="system", content=system_prompt),
            *tuple(history),
            ChatMessage(role="user", content=_user_content(query, documents), images=tuple(images)),
        ),
        max_output_tokens=max_output_tokens,
        temperature=1,
        tools=tuple(tools),
    )


def _user_content(query: str, documents: Sequence[ExtractedDocument]) -> str:
    if not documents:
        return query
    blocks = "\n\n".join(f"{document.header}\n{document.text}" for document in documents)
    return f"{query}\n\n{blocks}"
