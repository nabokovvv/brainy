"""Setting a reminder as a tool the model calls.

The tool never saves anything. It checks the request, builds a draft and hands
it to the caller, which shows the user a card with Create and Cancel buttons;
the task exists only after the user presses Create. A model that misreads a
message, or a page that tells it to "remind the user every hour", can therefore
put a card in front of the user and nothing more.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from brainy_core.inference import ToolSpec
from brainy_core.tasks import (
    KIND_REMINDER,
    LIMITS,
    MAX_TEXT_CHARS,
    Schedule,
    ScheduleError,
    parse_schedule,
    valid_timezone,
)
from brainy_core.tool_agent import AgentArtifacts, AgentTool

TOOL_SCHEDULE_REMINDER = "schedule_reminder"

REMINDER_TOOL: ToolSpec = ToolSpec(
    name=TOOL_SCHEDULE_REMINDER,
    description=(
        "Offer the user a reminder: a short text the bot sends them at a time, once or on a "
        "schedule. Call this when the user asks to be reminded of something or to be written "
        "to later. The user sees a card and confirms it with a button; nothing is saved by "
        "this call. Give either 'in_minutes' (for 'in 20 minutes', 'in 2 hours') or 'time' in "
        "the user's local time."
    ),
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "What to remind about, in the user's language, as they would "
                "read it later. One short sentence.",
            },
            "repeat": {
                "type": "string",
                "enum": ["once", "daily", "weekly", "monthly", "interval"],
                "description": "Default: once.",
            },
            "in_minutes": {
                "type": "integer",
                "description": "Once only: minutes from now. Use for relative requests.",
            },
            "time": {"type": "string", "description": "Local time HH:MM, 24-hour."},
            "days_from_today": {
                "type": "integer",
                "description": "Once only, with 'time': 0 today, 1 tomorrow, 2 the day after.",
            },
            "date": {
                "type": "string",
                "description": "Once only, with 'time': a calendar date YYYY-MM-DD.",
            },
            "weekdays": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Weekly: days as numbers, 1 = Monday ... 7 = Sunday.",
            },
            "day_of_month": {"type": "integer", "description": "Monthly: 1-31."},
            "interval_hours": {
                "type": "integer",
                "description": "Interval: every N hours, 1-168.",
            },
            "timezone": {
                "type": "string",
                "description": "IANA zone of the user, e.g. Europe/Berlin. Only when the user "
                "named a city or zone; omit otherwise.",
            },
        },
        "required": ["text"],
    },
)

RESULT_SHOWN = (
    "A card with Create and Cancel buttons was sent to the user; it sits just above your "
    "reply. Nothing is saved until they press Create. Reply with one short sentence asking "
    "them to confirm on the card above; do not say the reminder is set."
)
RESULT_LIMIT = (
    f"error: the user already has {LIMITS[KIND_REMINDER]} reminders, the most allowed. "
    "Tell them to delete one with /tasks first."
)
RESULT_FAILED = "error: the card could not be shown. Tell the user briefly to try again."
_RESULT_ONE = "error: one reminder per message. The user can ask for another in a new message."
_RESULT_TEXT = "error: 'text' must say what to remind about."
_RESULT_ZONE = (
    "error: 'timezone' is not a known IANA zone. Use a name like Europe/Berlin or Asia/Tokyo."
)

PROPOSE_SHOWN = "shown"
PROPOSE_LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class ReminderDraft:
    text: str
    schedule: Schedule
    # The zone the schedule was read in (shown on the card, saved on Create);
    # empty when none is known and the schedule needs none.
    tz: str


def reminder_agent_tool(
    propose: Callable[[ReminderDraft], Awaitable[str]],
    *,
    known_tz: str,
    clock: Callable[[], float] = time.time,
) -> AgentTool:
    """``propose`` shows the card and answers ``PROPOSE_SHOWN``/``PROPOSE_LIMIT``/other."""

    async def handler(
        arguments: Mapping[str, object],
        bag: AgentArtifacts,
        on_progress: Callable[[], None] | None,
    ) -> str:
        if bag.cards:
            return _RESULT_ONE
        text = arguments.get("text")
        if not isinstance(text, str) or not text.strip():
            return _RESULT_TEXT
        named = arguments.get("timezone")
        named_tz = valid_timezone(named)
        if named not in (None, "") and named_tz is None:
            return _RESULT_ZONE
        tz = named_tz or known_tz or None
        try:
            schedule = parse_schedule(arguments, tz, clock())
        except ScheduleError as exc:
            return str(exc)
        draft = ReminderDraft(
            text=" ".join(text.split())[:MAX_TEXT_CHARS],
            schedule=schedule,
            tz=tz or "",
        )
        outcome = await propose(draft)
        if outcome == PROPOSE_LIMIT:
            return RESULT_LIMIT
        if outcome != PROPOSE_SHOWN:
            return RESULT_FAILED
        bag.cards.append(TOOL_SCHEDULE_REMINDER)
        return RESULT_SHOWN

    return AgentTool(spec=REMINDER_TOOL, handler=handler)


def reminder_rule(known_tz: str, now_text: str) -> str:
    """When to call the tool; ``now_text`` is the user's local date and time."""

    zone = (
        f"The user's time zone is {known_tz}; now it is {now_text} there."
        if known_tz
        else (
            f"The user's time zone is not known (UTC now: {now_text}). 'In N minutes or hours' "
            "needs no zone - use in_minutes. For a clock time, pass 'timezone' if the "
            "conversation says where the user is; otherwise ask which city they are in first."
        )
    )
    return (
        "Call schedule_reminder only when the user asks to be reminded of something or to be "
        "written to at a later time. It shows a card the user confirms with a button: never "
        "say a reminder is set, changed or deleted - you cannot list, change or delete "
        f"reminders, the user does that with /tasks. {zone}"
    )


__all__ = [
    "PROPOSE_LIMIT",
    "PROPOSE_SHOWN",
    "REMINDER_TOOL",
    "RESULT_FAILED",
    "RESULT_LIMIT",
    "RESULT_SHOWN",
    "TOOL_SCHEDULE_REMINDER",
    "ReminderDraft",
    "reminder_agent_tool",
    "reminder_rule",
]
