"""Self-hosted SearXNG as the first search backend, the paid rotation as fallback.

SearXNG runs on the Orange Pi (tailnet only, JSON API, no quota). It asks a few
public engines at once, so it costs nothing per query but can be rate-limited by
those engines. The paid rotation (Tavily/Brave/SerpAPI/OmniRoute) is used only
when SearXNG fails or returns fewer than ``min_results`` results.

Identical queries are cached in memory for a few hours, whichever backend
answered. The cache is small and bounded; it holds result snippets only.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from brainy_core.providers.web_search import (
    SearchUnavailableError,
    TransientSearchError,
    WebSearchError,
    _clean_text,
    _json_object,
    _language,
)
from brainy_core.search import SearchProvider, SearchQuery, SearchResult


logger = logging.getLogger(__name__)

PROBE_QUERY = "weather forecast"
SNIPPET_LIMIT = 600


class SearxngSearchProvider:
    """Adapter for SearXNG's ``/search?format=json`` endpoint."""

    name = "searxng"

    def __init__(self, client: httpx.AsyncClient, base_url: str, timeout: float = 6.0) -> None:
        self._client = client
        self._url = f"{base_url.rstrip('/')}/search"
        self._timeout = timeout

    async def _get(self, query: str, language: str) -> Mapping[str, Any]:
        try:
            response = await self._client.get(
                self._url,
                params={"q": query, "format": "json", "language": language},
                timeout=self._timeout,
            )
        except (httpx.HTTPError, TimeoutError) as exc:
            raise TransientSearchError("searxng request failed") from exc
        if response.status_code != 200:
            raise TransientSearchError(f"searxng status {response.status_code}")
        return _json_object(response)

    async def search(self, request: SearchQuery) -> Sequence[SearchResult]:
        payload = await self._get(request.query, _language(request.language))
        return _parse(payload, request.limit, self.name)

    async def probe(self) -> set[str]:
        """Names of the engines that returned something for a plain query."""

        payload = await self._get(PROBE_QUERY, "en")
        engines: set[str] = set()
        for item in list(payload.get("results") or []) + list(payload.get("infoboxes") or []):
            if isinstance(item, Mapping):
                engines.update(str(name) for name in item.get("engines") or () if name)
        return engines

    async def aclose(self) -> None:
        return None


def _parse(payload: Mapping[str, Any], limit: int, provider: str) -> tuple[SearchResult, ...]:
    results: list[SearchResult] = []
    seen: set[str] = set()

    def add(title: Any, url: Any, snippet: Any) -> None:
        title_text = _clean_text(title, 300)
        url_text = str(url or "").strip()
        snippet_text = _clean_text(snippet, SNIPPET_LIMIT) or title_text
        if not title_text or not url_text or url_text in seen:
            return
        try:
            result = SearchResult(title_text, url_text, snippet_text, len(results) + 1, provider)
        except ValueError:
            return
        seen.add(url_text)
        results.append(result)

    # A Wikipedia infobox is a short checked paragraph: put it first.
    for box in payload.get("infoboxes") or ():
        if not isinstance(box, Mapping) or not box.get("content"):
            continue
        url = box.get("id") or next(
            (link.get("url") for link in box.get("urls") or () if isinstance(link, Mapping)), ""
        )
        add(box.get("infobox"), url, box.get("content"))
        break
    for item in payload.get("results") or ():
        if len(results) >= limit:
            break
        if isinstance(item, Mapping):
            add(item.get("title"), item.get("url"), item.get("content"))
    return tuple(results[:limit])


class SearchCache:
    """In-memory LRU of identical queries with a time limit."""

    def __init__(
        self,
        ttl_seconds: float,
        max_entries: int = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_entries
        self._clock = clock
        self._items: OrderedDict[tuple[str, str, int], tuple[float, tuple[SearchResult, ...]]] = (
            OrderedDict()
        )

    @staticmethod
    def key(request: SearchQuery) -> tuple[str, str, int]:
        return (
            " ".join(request.query.casefold().split()),
            _language(request.language),
            request.limit,
        )

    def get(self, request: SearchQuery) -> tuple[SearchResult, ...] | None:
        if self._ttl <= 0:
            return None
        key = self.key(request)
        item = self._items.get(key)
        if item is None:
            return None
        stored_at, results = item
        if self._clock() - stored_at > self._ttl:
            del self._items[key]
            return None
        self._items.move_to_end(key)
        return results

    def put(self, request: SearchQuery, results: Sequence[SearchResult]) -> None:
        if self._ttl <= 0 or not results:
            return
        key = self.key(request)
        self._items[key] = (self._clock(), tuple(results))
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)


class SearxngFirstProvider:
    """SearXNG first; the paid rotation only on failure or too few results."""

    name = "searxng+rotation"

    def __init__(
        self,
        searxng: SearxngSearchProvider,
        fallback: SearchProvider | None,
        *,
        min_results: int = 3,
        cache: SearchCache | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self._searxng = searxng
        self._fallback = fallback
        self._min_results = min_results
        self._cache = cache
        self._on_event = on_event

    def _emit(self, event: str) -> None:
        # Aggregate counters only; a broken counter must never break a search.
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                logger.warning("Search event hook failed event=%s", event)

    async def search(self, request: SearchQuery) -> Sequence[SearchResult]:
        try:
            return await self._search(request)
        except WebSearchError:
            self._emit("search_errors")
            raise

    async def _search(self, request: SearchQuery) -> Sequence[SearchResult]:
        if self._cache is not None:
            cached = self._cache.get(request)
            if cached is not None:
                logger.info("Search served source=cache results=%s", len(cached))
                self._emit("search_cache")
                return cached
        own: tuple[SearchResult, ...] = ()
        try:
            own = tuple(await self._searxng.search(request))
        except WebSearchError as exc:
            logger.warning("SearXNG failed type=%s", type(exc).__name__)
        enough = len(own) >= min(self._min_results, request.limit)
        if enough or self._fallback is None:
            if not own and self._fallback is None:
                raise SearchUnavailableError("searxng returned nothing")
            return self._store(request, own, "searxng")
        # Counted when the paid rotation is asked, whatever it answers: this is
        # the number that eats the monthly quota.
        self._emit("search_paid_fallback")
        try:
            paid = tuple(await self._fallback.search(request))
        except WebSearchError:
            if own:
                return self._store(request, own, "searxng")
            raise
        if len(paid) >= len(own):
            return self._store(request, paid, "fallback")
        return self._store(request, own, "searxng")

    def _store(
        self, request: SearchQuery, results: tuple[SearchResult, ...], source: str
    ) -> tuple[SearchResult, ...]:
        logger.info("Search served source=%s results=%s", source, len(results))
        if source == "searxng":
            self._emit("search_searxng")
        if self._cache is not None:
            self._cache.put(request, results)
        return results

    async def probe(self) -> set[str]:
        return await self._searxng.probe()

    async def aclose(self) -> None:
        if self._fallback is not None:
            close = getattr(self._fallback, "aclose", None)
            if close is not None:
                await close()


class EngineWatch:
    """Alert the owner when SearXNG is down or fewer than two engines answer.

    One bad probe can be a blip, so the alert needs two in a row; one
    "recovered" message follows after an alert.
    """

    def __init__(self, min_engines: int = 2, fail_limit: int = 2) -> None:
        self.min_engines = min_engines
        self.fail_limit = fail_limit
        self.fails = 0
        self.alerted = False

    def record(self, engines: set[str] | None) -> str | None:
        """Return the message to send, if any, for this probe result."""

        if engines is not None and len(engines) >= self.min_engines:
            self.fails = 0
            if self.alerted:
                self.alerted = False
                return "🟢 Brainy: SearXNG снова отвечает ({}).".format(", ".join(sorted(engines)))
            return None
        self.fails += 1
        if self.fails < self.fail_limit or self.alerted:
            return None
        self.alerted = True
        if engines is None:
            return "🔴 Brainy: SearXNG на Orange Pi не отвечает. Поиск идёт через платные API."
        names = ", ".join(sorted(engines)) or "ни один"
        return (
            f"🟡 Brainy: в SearXNG отвечают только: {names}. "
            "Остальные движки, похоже, заблокированы; поиск чаще уходит в платные API."
        )
