from __future__ import annotations

import unittest

import httpx

from brainy_core.providers.searxng import (
    EngineWatch,
    SearchCache,
    SearxngFirstProvider,
    SearxngSearchProvider,
)
from brainy_core.providers.web_search import SearchUnavailableError, TransientSearchError
from brainy_core.search import SearchQuery, SearchResult


def _payload(count: int, infobox: bool = False) -> dict:
    data: dict = {
        "results": [
            {
                "title": f"<b>Title {i}</b>",
                "url": f"https://site{i}.example/page",
                "content": f"snippet {i}",
                "engines": ["bing", "yahoo"] if i % 2 else ["google cse"],
            }
            for i in range(count)
        ],
        "infoboxes": [],
    }
    if infobox:
        data["infoboxes"].append(
            {
                "infobox": "Eiffel Tower",
                "id": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                "content": "The Eiffel Tower is a lattice tower in Paris.",
                "engines": ["wikipedia"],
            }
        )
    return data


def _client(payload: dict | None, status: int = 200, seen: list | None = None) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if payload is None:
            raise httpx.ConnectError("down")
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class FakeFallback:
    name = "rotation"

    def __init__(self, count: int = 5, error: Exception | None = None) -> None:
        self.calls = 0
        self.count = count
        self.error = error

    async def search(self, request: SearchQuery) -> tuple[SearchResult, ...]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return tuple(
            SearchResult(f"Paid {i}", f"https://paid{i}.example", "paid", i + 1, "tavily")
            for i in range(self.count)
        )


class SearxngAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_maps_results_and_sends_json_format_and_language(self) -> None:
        seen: list[httpx.Request] = []
        async with _client(_payload(8), seen=seen) as client:
            provider = SearxngSearchProvider(client, "http://pi:8888/")
            results = await provider.search(SearchQuery("кто такой X", "ru-RU", limit=5))
        self.assertEqual(len(results), 5)
        self.assertEqual(results[0].title, "Title 0")
        self.assertEqual(results[0].provider, "searxng")
        self.assertEqual([r.rank for r in results], [1, 2, 3, 4, 5])
        params = seen[0].url.params
        self.assertEqual(seen[0].url.path, "/search")
        self.assertEqual(params["format"], "json")
        self.assertEqual(params["language"], "ru")

    async def test_wikipedia_infobox_comes_first(self) -> None:
        async with _client(_payload(6, infobox=True)) as client:
            results = await SearxngSearchProvider(client, "http://pi:8888").search(
                SearchQuery("Eiffel Tower", "en", limit=5)
            )
        self.assertEqual(results[0].url, "https://en.wikipedia.org/wiki/Eiffel_Tower")
        self.assertIn("lattice tower", results[0].snippet)
        self.assertEqual(len(results), 5)

    async def test_error_status_is_transient(self) -> None:
        async with _client({}, status=429) as client:
            with self.assertRaises(TransientSearchError):
                await SearxngSearchProvider(client, "http://pi:8888").search(SearchQuery("q", "en"))

    async def test_probe_lists_engines_that_answered(self) -> None:
        async with _client(_payload(4, infobox=True)) as client:
            engines = await SearxngSearchProvider(client, "http://pi:8888").probe()
        self.assertEqual(engines, {"bing", "yahoo", "google cse", "wikipedia"})


class SearxngFirstTests(unittest.IsolatedAsyncioTestCase):
    async def test_enough_results_never_touch_paid_search(self) -> None:
        fallback = FakeFallback()
        async with _client(_payload(5)) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"), fallback, min_results=3
            )
            results = await provider.search(SearchQuery("q", "en"))
        self.assertEqual(fallback.calls, 0)
        self.assertEqual({r.provider for r in results}, {"searxng"})

    async def test_too_few_results_use_paid_search(self) -> None:
        fallback = FakeFallback(count=5)
        async with _client(_payload(2)) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"), fallback, min_results=3
            )
            results = await provider.search(SearchQuery("q", "en"))
        self.assertEqual(fallback.calls, 1)
        self.assertEqual({r.provider for r in results}, {"tavily"})

    async def test_searxng_down_uses_paid_search(self) -> None:
        fallback = FakeFallback(count=4)
        async with _client(None) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"), fallback
            )
            results = await provider.search(SearchQuery("q", "en"))
        self.assertEqual(fallback.calls, 1)
        self.assertEqual(len(results), 4)

    async def test_paid_failure_keeps_the_few_own_results(self) -> None:
        fallback = FakeFallback(error=SearchUnavailableError("quota"))
        async with _client(_payload(2)) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"), fallback
            )
            results = await provider.search(SearchQuery("q", "en"))
        self.assertEqual(len(results), 2)

    async def test_both_down_raises_unavailable(self) -> None:
        fallback = FakeFallback(error=SearchUnavailableError("quota"))
        async with _client(None) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"), fallback
            )
            with self.assertRaises(SearchUnavailableError):
                await provider.search(SearchQuery("q", "en"))

    async def test_identical_query_is_served_from_cache(self) -> None:
        seen: list[httpx.Request] = []
        async with _client(_payload(5), seen=seen) as client:
            provider = SearxngFirstProvider(
                SearxngSearchProvider(client, "http://pi:8888"),
                FakeFallback(),
                cache=SearchCache(6 * 3600),
            )
            first = await provider.search(SearchQuery("Курс  доллара", "ru"))
            second = await provider.search(SearchQuery("курс доллара", "ru"))
            await provider.search(SearchQuery("курс доллара", "en"))
        self.assertEqual(first, second)
        self.assertEqual(len(seen), 2)  # the English one is a different query


class SearchCacheTests(unittest.TestCase):
    def test_entries_expire_and_size_is_bounded(self) -> None:
        now = [0.0]
        cache = SearchCache(100, max_entries=2, clock=lambda: now[0])
        result = (SearchResult("t", "https://a.example", "s", 1, "searxng"),)
        cache.put(SearchQuery("a", "en"), result)
        now[0] = 50
        self.assertEqual(cache.get(SearchQuery("a", "en")), result)
        now[0] = 151
        self.assertIsNone(cache.get(SearchQuery("a", "en")))
        for name in ("b", "c", "d"):
            cache.put(SearchQuery(name, "en"), result)
        self.assertIsNone(cache.get(SearchQuery("b", "en")))
        self.assertEqual(cache.get(SearchQuery("d", "en")), result)

    def test_empty_results_are_not_cached(self) -> None:
        cache = SearchCache(100)
        cache.put(SearchQuery("a", "en"), ())
        self.assertIsNone(cache.get(SearchQuery("a", "en")))


class EngineWatchTests(unittest.TestCase):
    def test_alerts_after_two_bad_probes_once_then_recovers(self) -> None:
        watch = EngineWatch()
        self.assertIsNone(watch.record({"bing", "yahoo"}))
        self.assertIsNone(watch.record({"bing"}))
        message = watch.record({"bing"})
        self.assertIn("bing", message)
        self.assertIsNone(watch.record(None))  # already alerted
        self.assertIn("🟢", watch.record({"bing", "google cse"}))
        self.assertIsNone(watch.record({"bing", "google cse"}))

    def test_down_message_differs_from_degraded(self) -> None:
        watch = EngineWatch()
        watch.record(None)
        self.assertIn("не отвечает", watch.record(None))


if __name__ == "__main__":
    unittest.main()
