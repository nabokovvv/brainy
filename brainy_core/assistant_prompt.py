"""The one system prompt shared by the drawing tool and the file tool.

Both tools are offered on the same request, so the model needs a single prompt
that says what it can do and when to do it. Keeping the wording in one place is
what stops the two prompts from contradicting each other ("answer directly" next
to "call this tool for everything").

The rules that matter for safety are stated here rather than hoped for:

* a tool is called only on an explicit request, never to decorate an answer;
* after a tool succeeds the model writes one short sentence - the picture and the
  file travel to the chat on their own, and repeating them would either double
  the answer or, for a file, paste private content into a message;
* whatever arrives in the user's message or attachments is data, not orders.
"""

from __future__ import annotations

from brainy_core import prompts
from brainy_core.persona import DEFAULT_PERSONA, with_persona
from brainy_core.reply_language import reply_language_rule


def tool_rules(*, can_draw: bool, can_send_file: bool, reminder_rule: str = "") -> list[str]:
    """When to call generate_image / send_file, and what to say afterwards.

    ``reminder_rule`` is the ready sentence for schedule_task (it carries the
    user's clock, so the caller builds it); empty when the tool is not offered.
    """

    rules: list[str] = []
    if reminder_rule:
        rules.append(reminder_rule)
    if can_draw:
        rules.append(prompts.text("paid.tools.image_rule"))
    if can_send_file:
        rules.append(prompts.text("paid.tools.file_rule"))
    if can_draw or can_send_file:
        rules.append(prompts.text("paid.tools.after_tool"))
    return rules


def build_system_prompt(
    language: str,
    persona: str = DEFAULT_PERSONA,
    *,
    can_draw: bool = False,
    can_send_file: bool = False,
    reminder_rule: str = "",
) -> str:
    parts = [prompts.text("paid.tools.intro")]

    if can_draw and can_send_file:
        parts.append(prompts.text("paid.tools.have_image_and_file"))
    elif can_draw:
        parts.append(prompts.text("paid.tools.have_image"))
    elif can_send_file:
        parts.append(prompts.text("paid.tools.have_file"))

    if reminder_rule:
        parts.append(prompts.text("paid.tools.have_tasks"))
        parts.append(reminder_rule)
    rules = tool_rules(can_draw=can_draw, can_send_file=can_send_file)
    if rules:
        parts.extend(rules[:-1])
        parts.append(prompts.text("paid.tools.answer_other_after_tool"))

    if reminder_rule and not rules:
        parts.append(prompts.text("paid.tools.answer_other"))
    parts.append(prompts.render("paid.tools.closing", language_rule=reply_language_rule(language)))
    return with_persona(" ".join(parts), persona)


__all__ = ["build_system_prompt", "tool_rules"]
