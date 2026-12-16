"""Setting a reminder or a scheduled request as a tool the model calls.

A reminder is the user's own text sent back at a time. A scheduled request is
a request the bot carries out at a time and sends the result of ("every
morning, a summary of crypto news"); with ``web`` it may search.

The tool never saves anything. It checks the request, builds a draft and hands
it to the caller, which shows the user a card with Create and Cancel buttons;
the task exists only after the user presses Create. A model that misreads a
message, or a page that tells it to "remind the user every hour", can therefore
put a card in front of the user and nothing more. Scheduled requests run at
most once a day each, which is also what the daily run limit counts.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from brainy_core.inference import ToolSpec
from brainy_core.tasks import (
    KIND_REMINDER,
    KIND_REQUEST,
    KIND_REQUEST_WEB,
    LIMITS,
    MAX_TEXT_CHARS,
    REPEAT_INTERVAL,
    Schedule,
    ScheduleError,
    parse_schedule,
    valid_timezone,
)
from brainy_core.tool_agent import AgentArtifacts, AgentTool

TOOL_SCHEDULE_TASK = "schedule_task"
# The name of release 1; kept so old imports read the same tool.
TOOL_SCHEDULE_REMINDER = TOOL_SCHEDULE_TASK

TASK_TOOL: ToolSpec = ToolSpec(
    name=TOOL_SCHEDULE_TASK,
    description=(
        "Offer the user a task the bot runs at a time, once or on a schedule. kind=reminder: "
        'the bot sends the user\'s own short text back ("remind me to call the bank"). '
        "kind=request: the bot carries out a request at that time and sends the result "
        '("every morning send me a summary of crypto news", "every Monday give me a new '
        'English word"). The user sees a card and confirms it with a button; nothing is '
        "saved by this call. Give either 'in_minutes' (for 'in 20 minutes', 'in 2 hours') or "
        "'time' in the user's local time."
    ),
    parameters={
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["reminder", "request"],
                "description": "Default: reminder.",
            },
            "text": {
                "type": "string",
                "description": "In the user's language. For a reminder: what to remind about, "
                "as they would read it later, one short sentence. For a request: the request "
                "itself, complete and self-contained, as the bot will carry it out each time.",
            },
            "web": {
                "type": "boolean",
                "description": "Request only: true when each run needs fresh information from "
                "the web (news, prices, weather, events, anything that changes); false when "
                "the model can answer by itself (a word, a quote, a workout, an idea).",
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
                "description": "Reminder only, interval: every N hours, 1-168.",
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
    "them to confirm on the card above; do not say the task is set and do not carry out "
    "the request now."
)
RESULT_LIMIT = (
    f"error: the user already has {LIMITS[KIND_REMINDER]} reminders, the most allowed. "
    "Tell them to delete one with /tasks first."
)
RESULT_LIMIT_REQUEST = (
    f"error: the user already has {LIMITS[KIND_REQUEST]} scheduled requests without web "
    "search, the most allowed. Tell them to delete one with /tasks first."
)
RESULT_LIMIT_REQUEST_WEB = (
    f"error: the user already has {LIMITS[KIND_REQUEST_WEB]} scheduled request with web "
    "search, the most allowed. Tell them to delete it with /tasks first, or ask whether "
    "this request can run without the web."
)
_RESULT_LIMITS = {
    KIND_REMINDER: RESULT_LIMIT,
    KIND_REQUEST: RESULT_LIMIT_REQUEST,
    KIND_REQUEST_WEB: RESULT_LIMIT_REQUEST_WEB,
}
RESULT_FAILED = "error: the card could not be shown. Tell the user briefly to try again."
_RESULT_ONE = "error: one task per message. The user can ask for another in a new message."
_RESULT_TEXT = "error: 'text' must say what to remind about or what to do."
_RESULT_KIND = "error: 'kind' must be reminder or request."
_RESULT_REQUEST_INTERVAL = (
    "error: a scheduled request runs at most once a day. Use daily, weekly, monthly or once."
)
_RESULT_ZONE = (
    "error: 'timezone' is not a known IANA zone. Use a name like Europe/Berlin or Asia/Tokyo."
)

PROPOSE_SHOWN = "shown"
PROPOSE_LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class TaskDraft:
    text: str
    schedule: Schedule
    # The zone the schedule was read in (shown on the card, saved on Create);
    # empty when none is known and the schedule needs none.
    tz: str
    kind: str = KIND_REMINDER


# Release 1 name.
ReminderDraft = TaskDraft


def task_agent_tool(
    propose: Callable[[TaskDraft], Awaitable[str]],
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
        asked = str(arguments.get("kind") or "reminder").strip().lower()
        if asked == "reminder":
            kind = KIND_REMINDER
        elif asked == "request":
            web = arguments.get("web")
            kind = KIND_REQUEST_WEB if web is True or str(web).lower() == "true" else KIND_REQUEST
            if str(arguments.get("repeat") or "").strip().lower() == REPEAT_INTERVAL:
                return _RESULT_REQUEST_INTERVAL
        else:
            return _RESULT_KIND
        named = arguments.get("timezone")
        named_tz = valid_timezone(named)
        if named not in (None, "") and named_tz is None:
            return _RESULT_ZONE
        tz = named_tz or known_tz or None
        try:
            schedule = parse_schedule(arguments, tz, clock())
        except ScheduleError as exc:
            return str(exc)
        draft = TaskDraft(
            text=" ".join(text.split())[:MAX_TEXT_CHARS],
            schedule=schedule,
            tz=tz or "",
            kind=kind,
        )
        outcome = await propose(draft)
        if outcome == PROPOSE_LIMIT:
            return _RESULT_LIMITS[kind]
        if outcome != PROPOSE_SHOWN:
            return RESULT_FAILED
        bag.cards.append(TOOL_SCHEDULE_TASK)
        return RESULT_SHOWN

    return AgentTool(spec=TASK_TOOL, handler=handler)


# Release 1 names.
REMINDER_TOOL = TASK_TOOL
reminder_agent_tool = task_agent_tool


def task_rule(known_tz: str, now_text: str) -> str:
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
        "Call schedule_task only when the user asks to be reminded of something, to be "
        "written to later, or to have something done for them regularly or at a set time. "
        "For a request to run later, do not carry it out now: offer the task. A user can "
        f"have {LIMITS[KIND_REQUEST_WEB]} scheduled request with web search and "
        f"{LIMITS[KIND_REQUEST]} without, each run at most once a day. The tool shows a card "
        "the user confirms with a button: never say a task is set, changed or deleted - you "
        "cannot list, change or delete tasks, the user does that with /tasks. "
        f"{zone}"
    )


reminder_rule = task_rule


__all__ = [
    "PROPOSE_LIMIT",
    "PROPOSE_SHOWN",
    "REMINDER_TOOL",
    "RESULT_FAILED",
    "RESULT_LIMIT",
    "RESULT_LIMIT_REQUEST",
    "RESULT_LIMIT_REQUEST_WEB",
    "RESULT_SHOWN",
    "TASK_TOOL",
    "TOOL_SCHEDULE_REMINDER",
    "TOOL_SCHEDULE_TASK",
    "ReminderDraft",
    "TaskDraft",
    "reminder_agent_tool",
    "reminder_rule",
    "task_agent_tool",
    "task_rule",
]
