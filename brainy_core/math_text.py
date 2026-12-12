"""Formulas as plain text: Telegram and our files cannot render LaTeX.

Models trained on ChatGPT-style output write maths as ``$t = \\frac{690}{60}$``.
Telegram shows that literally, and the Markdown converter treats any pair of
dollar signs as a formula - so "$5-$10" lost both dollar signs and came out as
monospace "5-10". This module turns real formulas into Unicode text
("t = 690/60") and escapes every remaining dollar sign, so prices stay prices.
Code spans and fenced blocks are left untouched.
"""

from __future__ import annotations

import re

MATH_RULE = (
    "Write formulas as plain text with Unicode symbols (for example 690 / 60 = 11,5 h, "
    "x² + y², √2, ×, ÷, ≤, π), never LaTeX or $...$: the chat cannot render it."
)

_FENCE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.DOTALL)
_DISPLAY = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_PAREN = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
# $...$ that looks like maths: no space after the opening sign, none before the
# closing one, no digit right after it ("$5 and $10" is money, not a formula).
_INLINE = re.compile(r"(?<![\\$\w])\$(?=\S)([^$\n]+?)(?<=\S)\$(?![\d$])")
_MATHY = re.compile(r"\\[A-Za-z]+|[\^_=]|\{|^[A-Za-z]$")
_SIMPLE_ARG = r"\{([^{}]*)\}"


def _sqrt(match: re.Match[str]) -> str:
    inner = match.group(1).strip()
    return "√" + inner if len(inner) == 1 else f"√({inner})"


def _formula(source: str) -> str:
    from telegramify_markdown.latex_escape.helper import LatexToUnicodeHelper

    text = re.sub(r"\\[dt]frac", r"\\frac", source)
    text = re.sub(r"\\(left|right|big|Big|bigg|Bigg)(?![A-Za-z])", "", text)
    for _ in range(4):
        text = re.sub(r"\\sqrt" + _SIMPLE_ARG, _sqrt, text)
    text = LatexToUnicodeHelper().convert(text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _convert_prose(text: str) -> str:
    def display(match: re.Match[str]) -> str:
        return _formula(match.group(1) or match.group(2) or "")

    def inline(match: re.Match[str]) -> str:
        body = match.group(1)
        if not _MATHY.search(body):
            return match.group(0)
        return _formula(body)

    text = _DISPLAY.sub(display, text)
    text = _PAREN.sub(lambda m: _formula(m.group(1)), text)
    text = _INLINE.sub(inline, text)
    # Whatever dollar signs remain are literal: escape them so the Markdown
    # renderers never read a pair of prices as a formula.
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def latex_to_text(text: str) -> str:
    """Return ``text`` with LaTeX formulas as Unicode and literal ``$`` escaped."""

    if not text or ("$" not in text and "\\(" not in text and "\\[" not in text):
        return text
    parts = _FENCE.split(text)
    return "".join(part if index % 2 else _convert_prose(part) for index, part in enumerate(parts))


__all__ = ["MATH_RULE", "latex_to_text"]
