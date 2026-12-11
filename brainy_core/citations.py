"""Which sources go under a web answer: the ones its text rests on, one per site.

Search order is not evidence: a live answer quoted the central bank's euro rate
from the fourth page it read, while the three links under it pointed at news
sites (two of them on one host). Here a source is kept when the text the model
was shown from it contains a figure of the answer, and sources are ordered by
how much of the answer they hold. Dates do not count: "на 11.12.2026" is on
every page about today's rate and says when, not what.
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


def rank_sources(
    candidates: Sequence[tuple[str, str]], answer: str, question: str = ""
) -> list[int]:
    """Indexes into ``candidates`` (url, text seen from it) to show, best first.

    Figures decide which sources stay: when some candidates hold a figure of the
    answer that others do not, only those stay. Words only order them - a filter
    on words would drop a page the answer paraphrased in another language. One
    index per site; ties keep the given order, which is the caller's preference.
    """

    seen = [(figures(text), stems(text)) for _, text in candidates]
    # What the question already says (its amount, its words) is no sign of use.
    answer_figures = figures(answer) - figures(question)
    answer_words = stems(answer) - stems(question)
    support = [
        (len(answer_figures & seen_figures), len(answer_words & seen_words))
        for seen_figures, seen_words in seen
    ]
    order = list(range(len(candidates)))
    if any(found for found, _ in support):
        order = [index for index in order if support[index][0]]
    order.sort(key=lambda index: (-support[index][0], -support[index][1]))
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
