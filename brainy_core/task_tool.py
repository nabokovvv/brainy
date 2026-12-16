"""Setting a reminder or a scheduled request as a tool the model calls.

A reminder is the user's own text sent back at a time. A scheduled request is
a request the bot carries out at a time and sends the result of ("every
morning, a summary of crypto news"); with ``web`` it may search. A page watch
reads one web page once a day and tells the user when what they watch for
changed; the page is read before the card is shown, so a page the bot cannot
read is refused at once.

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
from brainy_core.page_watch import MIN_PAGE_CHARS, PageText
from brainy_core.tasks import (
    KIND_MONITOR,
    KIND_REMINDER,
    KIND_REQUEST,
    KIND_REQUEST_WEB,
    LIMITS,
    MAX_TEXT_CHARS,
    REPEAT_DAILY,
    REPEAT_INTERVAL,
    REPEAT_ONCE,
    Schedule,
    ScheduleError,
    parse_schedule,
    valid_timezone,
)
from brainy_core.tool_agent import AgentArtifacts, AgentTool
from brainy_core.web_safety import is_safe_public_http_url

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
        'English word"). kind=monitor: the bot reads one web page the user gave, once a day, '
        'and writes only when what they watch for changed ("tell me when the price on this '
        'page changes", "watch the terms of this promotion"). The user sees a card and '
        "confirms it with a button; nothing is saved by this call. Give either 'in_minutes' "
        "(for 'in 20 minutes', 'in 2 hours') or 'time' in the user's local time."
    ),
    parameters={
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "enum": ["reminder", "request", "monitor"],
                "description": "Default: reminder.",
            },
            "url": {
                "type": "string",
                "description": "Monitor only: the full http(s) address of the page, exactly "
                "as the user gave it.",
            },
            "text": {
                "type": "string",
                "description": "In the user's language. For a reminder: what to remind about, "
                "as they would read it later, one short sentence. For a request: the request "
                "itself, complete and self-contained, as the bot will carry it out each time. "
                "For a monitor: what to watch for on the page, e.g. 'the price of the iPhone 16' "
                "or 'the terms of the winter promotion'.",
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
    f"error: the user already has {LIMITS[KIND_REQUEST]} tasks without web search "
    "(scheduled requests and page watches together), the most allowed. Tell them to delete "
    "one with /tasks first."
)
RESULT_LIMIT_REQUEST_WEB = (
    f"error: the user already has {LIMITS[KIND_REQUEST_WEB]} scheduled request with web "
    "search, the most allowed. Tell them to delete it with /tasks first, or ask whether "
    "this request can run without the web."
)
_RESULT_LIMITS = {
    KIND_REMINDER: RESULT_LIMIT,
    KIND_REQUEST: RESULT_LIMIT_REQUEST,
    KIND_MONITOR: RESULT_LIMIT_REQUEST,
    KIND_REQUEST_WEB: RESULT_LIMIT_REQUEST_WEB,
}
RESULT_FAILED = "error: the card could not be shown. Tell the user briefly to try again."
_RESULT_ONE = "error: one task per message. The user can ask for another in a new message."
_RESULT_TEXT = "error: 'text' must say what to remind about or what to do."
_RESULT_KIND = "error: 'kind' must be reminder, request or monitor."
_RESULT_REQUEST_INTERVAL = (
    "error: a scheduled request runs at most once a day. Use daily, weekly, monthly or once."
)
_RESULT_MONITOR_URL = (
    "error: 'url' must be the full public http(s) address of the page the user gave. Ask "
    "them for the link if they did not give one."
)
_RESULT_MONITOR_REPEAT = (
    "error: a page is checked at most once a day. Use daily, weekly or monthly."
)
_RESULT_MONITOR_OFF = "error: page watching is not available right now. Tell the user."
_PAGE_FAILURES = {
    "unsafe": "the address is not a public web page",
    "status 401": "the page needs a login (HTTP 401)",
    "status 403": "the site refuses automated visitors (HTTP 403)",
    "status 404": "the page does not exist (HTTP 404)",
    "status 429": "the site is limiting visitors right now (HTTP 429)",
    "type": "the address is not an HTML page (a file, an image or an app)",
    "size": "the page is larger than 2 MB",
    "timeout": "the site did not answer within 10 seconds",
    "redirects": "the address redirects too many times",
}
_RESULT_PAGE_EMPTY = (
    "error: the page has almost no readable text: it is probably built by JavaScript or "
    "hidden behind a bot check, so the bot cannot watch it. No card was shown. Tell the user "
    "briefly."
)


def _page_error(reason: str) -> str:
    why = _PAGE_FAILURES.get(reason) or (
        f"the site answered with an error ({reason.upper()})"
        if reason.startswith("status")
        else "the site could not be reached"
    )
    return (
        f"error: the bot could not read that page: {why}. No card was shown. Tell the user "
        "briefly; the page cannot be watched."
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
    # A monitor's page and its first reading (the baseline the first check uses).
    url: str = ""
    page: str = ""
    page_cut: bool = False


# Release 1 name.
ReminderDraft = TaskDraft


def task_agent_tool(
    propose: Callable[[TaskDraft], Awaitable[str]],
    *,
    known_tz: str,
    clock: Callable[[], float] = time.time,
    load_page: Callable[[str], Awaitable[tuple[PageText | None, str]]] | None = None,
) -> AgentTool:
    """``propose`` shows the card and answers ``PROPOSE_SHOWN``/``PROPOSE_LIMIT``/other.

    ``load_page(url)`` reads a page for a monitor: ``(text, "")`` or ``(None, reason)``.
    Without it a monitor is refused.
    """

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
        default_clock = False
        if asked == "reminder":
            kind = KIND_REMINDER
        elif asked == "request":
            web = arguments.get("web")
            kind = KIND_REQUEST_WEB if web is True or str(web).lower() == "true" else KIND_REQUEST
            if str(arguments.get("repeat") or "").strip().lower() == REPEAT_INTERVAL:
                return _RESULT_REQUEST_INTERVAL
        elif asked == "monitor":
            kind = KIND_MONITOR
            if load_page is None:
                return _RESULT_MONITOR_OFF
            repeat = str(arguments.get("repeat") or REPEAT_DAILY).strip().lower()
            if repeat in (REPEAT_ONCE, REPEAT_INTERVAL):
                return _RESULT_MONITOR_REPEAT
            arguments = {**arguments, "repeat": repeat}
            if not arguments.get("time"):
                # "Watch this page" names no time: the morning will do, and with
                # no known zone it is 09:00 UTC rather than a question first.
                arguments["time"] = "09:00"
                default_clock = True
        else:
            return _RESULT_KIND
        named = arguments.get("timezone")
        named_tz = valid_timezone(named)
        if named not in (None, "") and named_tz is None:
            return _RESULT_ZONE
        tz = named_tz or known_tz or None
        try:
            # The UTC default is for the schedule only: it is not the user's zone
            # and is never saved as one (the draft keeps tz empty).
            schedule = parse_schedule(arguments, tz or ("UTC" if default_clock else None), clock())
        except ScheduleError as exc:
            return str(exc)
        url, page = "", None
        if kind == KIND_MONITOR:
            url = str(arguments.get("url") or "").strip()
            if len(url) > 2000 or not is_safe_public_http_url(url):
                return _RESULT_MONITOR_URL
            # Read now: a page the bot cannot read must not become a task.
            page, reason = await load_page(url)
            if page is None:
                return _page_error(reason)
            if len(page.text) < MIN_PAGE_CHARS:
                return _RESULT_PAGE_EMPTY
        draft = TaskDraft(
            text=" ".join(text.split())[:MAX_TEXT_CHARS],
            schedule=schedule,
            tz=tz or "",
            kind=kind,
            url=url,
            page=page.text if page else "",
            page_cut=bool(page and page.cut),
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
        "For a request to run later, do not carry it out now: offer the task. To be told when "
        "something on a web page changes (a price, terms, a list), use kind=monitor with the "
        "page's link; ask for the link if there is none. A user can have "
        f"{LIMITS[KIND_REQUEST_WEB]} scheduled request with web search and "
        f"{LIMITS[KIND_REQUEST]} tasks without it (requests and page watches together), each "
        "run at most once a day. The tool shows a card "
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
