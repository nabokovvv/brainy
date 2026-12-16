"""The bot's instructions to the model, read from ``prompts.toml``.

Every system prompt lives in that one file, split into ``[free]`` and ``[paid]``
sections so the owner can edit the wording without touching code. The code only
fills in the ``{placeholders}``: the language code, the clock, limits.

The file is read once, on first use. ``validate()`` runs at startup and stops
the bot when a section is missing or a placeholder was renamed, dropped or
added: a typo must not turn into a prompt that silently says "{zone}" to every
user. Line breaks and runs of spaces in the file are collapsed to one space, so
a paragraph can be wrapped freely.
"""

from __future__ import annotations

import os
import string
import tomllib
from functools import cache
from pathlib import Path

PROMPTS_PATH = Path(
    os.environ.get("BRAINY_PROMPTS_FILE") or Path(__file__).resolve().parents[1] / "prompts.toml"
)

# Every prompt the code asks for, with the exact placeholders it fills in.
SCHEMA: dict[str, frozenset[str]] = {
    key: frozenset(fields)
    for key, fields in {
        "shared.language_rule": ("language", "math"),
        "shared.math": (),
        "shared.documents": (),
        "shared.voice_note": (),
        "personas.assistant": (),
        "personas.kawaii": (),
        "personas.bro": (),
        "personas.sarcastic": (),
        "free.chat": ("language_rule",),
        "free.about": (),
        "paid.chat_tools_failed": ("language_rule",),
        "paid.tools.intro": (),
        "paid.tools.have_image_and_file": (),
        "paid.tools.have_image": (),
        "paid.tools.have_file": (),
        "paid.tools.have_tasks": (),
        "paid.tools.image_rule": (),
        "paid.tools.file_rule": (),
        "paid.tools.after_tool": (),
        "paid.tools.answer_other_after_tool": (),
        "paid.tools.answer_other": (),
        "paid.tools.closing": ("language_rule",),
        "paid.tasks.rule": ("limit_web", "limit_plain", "zone"),
        "paid.tasks.zone_known": ("timezone", "now"),
        "paid.tasks.zone_unknown": ("now",),
        "paid.web.agent": ("today", "language_rule"),
        "paid.web.grounded": ("language",),
        "paid.web.planner": ("language", "count_rule"),
        "paid.web.planner_one": (),
        "paid.web.planner_two": (),
        "paid.scheduled.rule": ("now",),
        "paid.scheduled.plain": ("scheduled_rule", "language_rule"),
        "paid.monitor.system": ("now", "nothing", "language_rule"),
        "paid.files.agent": ("language_rule",),
        "paid.files.writer": ("format_hint", "language"),
        "paid.files.formats.md": (),
        "paid.files.formats.txt": (),
        "paid.files.formats.csv": (),
        "paid.files.formats.tsv": (),
        "paid.files.formats.json": (),
        "paid.files.formats.html": (),
        "paid.files.formats.docx": (),
        "paid.files.formats.xlsx": (),
        "paid.files.formats.pdf": (),
        "paid.files.formats.default": (),
        "paid.images.agent": ("language_rule",),
        "paid.images.no_tool": ("language_rule",),
    }.items()
}

# Prompts that may be empty: the default persona adds nothing.
_MAY_BE_EMPTY = frozenset({"personas.assistant"})


class PromptsError(RuntimeError):
    """prompts.toml is missing, unreadable or does not match the code."""


def _flatten(table: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for name, value in table.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{key}."))
        else:
            flat[key] = value
    return flat


def _fields(text: str) -> set[str]:
    try:
        return {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}
    except ValueError as exc:
        raise ValueError(f"broken braces ({exc})") from None


def parse(raw: str) -> dict[str, str]:
    """Check the file's text against ``SCHEMA``; every problem is listed at once."""

    try:
        flat = _flatten(tomllib.loads(raw))
    except tomllib.TOMLDecodeError as exc:
        raise PromptsError(f"prompts file is not valid TOML: {exc}") from None
    problems: list[str] = []
    prompts: dict[str, str] = {}
    for key, expected in SCHEMA.items():
        value = flat.get(key)
        if not isinstance(value, str):
            problems.append(f"{key}: missing" if value is None else f"{key}: not a text")
            continue
        text = " ".join(value.split())
        if not text and key not in _MAY_BE_EMPTY:
            problems.append(f"{key}: empty")
            continue
        try:
            found = _fields(text)
        except ValueError as exc:
            problems.append(f"{key}: {exc}")
            continue
        if found - expected:
            problems.append(f"{key}: unknown placeholder {sorted(found - expected)}")
        if expected - found:
            problems.append(f"{key}: missing placeholder {sorted(expected - found)}")
        prompts[key] = text
    for key in sorted(set(flat) - set(SCHEMA)):
        problems.append(f"{key}: not used by the bot (typo in the name?)")
    if problems:
        raise PromptsError("prompts file does not match the bot: " + "; ".join(problems))
    return prompts


@cache
def _prompts() -> dict[str, str]:
    try:
        raw = PROMPTS_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptsError(f"cannot read {PROMPTS_PATH}: {exc.strerror}") from None
    return parse(raw)


def validate() -> int:
    """Load and check the file now; returns how many prompts it holds."""

    return len(_prompts())


def text(key: str) -> str:
    """A prompt without placeholders."""

    return _prompts()[key]


def render(key: str, **values: object) -> str:
    """A prompt with its placeholders filled in; every one must be given."""

    template = _prompts()[key]
    missing = SCHEMA[key] - values.keys()
    if missing:
        raise KeyError(f"{key} needs {sorted(missing)}")
    return template.format(**values) if SCHEMA[key] else template


__all__ = ["PROMPTS_PATH", "SCHEMA", "PromptsError", "parse", "render", "text", "validate"]
