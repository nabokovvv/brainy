"""Which sources go under a web answer: the ones its text rests on, one per site.

Search order is not evidence: a live answer quoted the central bank's euro rate
from the fourth page it read, while the three links under it pointed at news
sites (two of them on one host). Here sources are ordered by how much of the
answer the text the model saw from them holds - its figures first, then its
words - and when the answer has a specific figure (three digits or more, such as
"89,87"), only the sources holding that figure stay. Dates do not count:
"на 11.12.2026" is on every page about today's rate and says when, not what. A
two-digit number ("31 декабря", "$20") is too common to drop a source on.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from urllib.parse import urlsplit

_WORD = re.compile(r"\w{3,}")
_FIGURE = re.compile(r"\d+(?:[.,]\d+)*")
_DATE = re.compile(r"\d{1,2}\.\d{1,2}\.\d{2,4}|(?:19|20)\d\d")


def stems(text: str) -> set[str]:
    """Crude word stems ("курса" and "курс" meet); figures are left to ``figures``."""

    return {word.casefold()[:4] for word in _WORD.findall(text) if not word.isdigit()}


def figures(text: str) -> set[str]:
    """Numbers with two or more digits, dates left out; "90,0556" equals "90.0556"."""

    return {
        found.replace(",", ".")
        for found in _FIGURE.findall(text)
        if sum(char.isdigit() for char in found) >= 2
        and not _DATE.fullmatch(found.replace(",", "."))
    }


def site(url: str) -> str:
    """The host a link is shown by, without ``www.``."""

    try:
        host = (urlsplit(url).hostname or url).lower()
    except ValueError:
        host = url.lower()
    return host[4:] if host.startswith("www.") else host


def _digits(figure: str) -> int:
    return sum(char.isdigit() for char in figure)


def _holds(answer_figure: str, seen: set[str]) -> bool:
    """The answer may round what the page says: "89,87" is "89,8726" to two places."""

    if answer_figure in seen:
        return True
    if "." not in answer_figure:
        return False
    places = len(answer_figure.split(".")[-1])
    try:
        target = float(answer_figure)
    except ValueError:
        return False
    for figure in seen:
        if "." not in figure:
            continue
        try:
            value = float(figure)
        except ValueError:
            continue
        if round(value, places) == target or figure.startswith(answer_figure):
            return True
    return False


def rank_sources(
    candidates: Sequence[tuple[str, str]], answer: str, question: str = ""
) -> list[int]:
    """Indexes into ``candidates`` (url, text seen from it) to show, best first.

    Score: the digits of the answer's figures a candidate holds, then the words
    it shares with the answer. When some candidate holds a specific figure of the
    answer (three or more digits), only candidates holding one stay.
    Words only order: a filter on words would drop a page the answer paraphrased
    in another language. One index per site; ties keep the given order.
    """

    # What the question already says (its amount, its words) is no sign of use.
    answer_figures = figures(answer) - figures(question)
    answer_words = stems(answer) - stems(question)
    held: list[set[str]] = []
    shared_words: list[int] = []
    for _, text in candidates:
        seen_figures = figures(text)
        held.append({figure for figure in answer_figures if _holds(figure, seen_figures)})
        shared_words.append(len(answer_words & stems(text)))
    support = [sum(_digits(figure) for figure in found) for found in held]
    order = list(range(len(candidates)))
    # A specific figure (three or more digits) decides: "11" of "11 декабря" on a
    # news page is no sign that the page gave the rate.
    specific = [{figure for figure in found if _digits(figure) >= 3} for found in held]
    if any(specific):
        order = [index for index in order if specific[index]]
    order.sort(key=lambda index: (-support[index], -shared_words[index]))
    picked: list[int] = []
    sites: set[str] = set()
    for index in order:
        # Links are shown by site name, so a second page of one site reads as a repeat.
        name = site(candidates[index][0])
        if name in sites:
            continue
        sites.add(name)
        picked.append(index)
    return picked


__all__ = ["figures", "rank_sources", "site", "stems"]
