from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from brainy_core import images
from brainy_core.images import (
    MAX_PROMPT_CHARS,
    REASON_FILTERED,
    REASON_LIMIT,
    REASON_UNAVAILABLE,
    DailyAttemptLimiter,
    ImageError,
    ImageGenerator,
    clean_prompt,
)
from brainy_core.providers.remote import DailyRequestBudget

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 2000 + b"\xff\xd9"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 2000 + b"IEND\xaeB`\x82"
WEBP = b"RIFF\x40\x00\x00\x00WEBP" + b"\x00" * 2000
TINY_JPEG = b"\xff\xd8\xff\xff\xd9"


def _encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _body(data: bytes = JPEG, **extra: object) -> dict[str, object]:
    return {"created": 1, "data": [{"b64_json": _encoded(data), **extra}]}


def _replying(body: object, status: int = 200):
    async def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, (bytes, str)):
            return httpx.Response(status, content=body, request=request)
        return httpx.Response(status, json=body, request=request)

    return handler


async def _generate(handler, *, prompt: str = "a red fox", budget=None, models=("vendor/one",)):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        generator = ImageGenerator(
            base_url="http://127.0.0.1:20131/v1",
            api_key="test-key",
            models=models,
            budget=budget,
            client=client,
            timeout_seconds=5.0,
        )
        return await generator.generate(prompt)


class ImageGeneratorTests(unittest.IsolatedAsyncioTestCase):
    async def _assert_fails(self, handler, reason: str, *, budget=None) -> ImageError:
        with self.assertRaises(ImageError) as caught:
            await _generate(handler, budget=budget)
        self.assertEqual(caught.exception.reason, reason)
        return caught.exception

    async def test_returns_the_picture_from_one_bounded_request(self) -> None:
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=_body(), request=request)

        image = await _generate(handler, prompt="  a red\n fox ")

        self.assertEqual(image.data, JPEG)
        self.assertEqual((image.mime_type, image.extension), ("image/jpeg", "jpg"))
        self.assertEqual(image.model, "vendor/one")
        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), "http://127.0.0.1:20131/v1/images/generations")
        self.assertEqual(requests[0].headers["Authorization"], "Bearer test-key")
        self.assertFalse(requests[0].extensions.get("follow_redirects", False))
        payload = json.loads(requests[0].content)
        self.assertEqual(
            payload,
            {
                "model": "vendor/one",
                "prompt": "a red fox",
                "n": 1,
                "response_format": "b64_json",
            },
        )

    async def test_an_explicit_size_is_sent_when_configured(self) -> None:
        seen: list[dict] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(200, json=_body(), request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            generator = ImageGenerator(
                base_url="http://127.0.0.1:20131/v1",
                api_key="k",
                models=("vendor/one",),
                client=client,
                size="1024x1024",
            )
            await generator.generate("a fox")

        self.assertEqual(seen[0]["size"], "1024x1024")

    async def test_png_with_trailing_zero_padding_is_recognised(self) -> None:
        # Some encoders pad the file after IEND; the picture is still valid.
        padded = PNG + b"\x00" * 40

        image = await _generate(_replying(_body(padded)))

        self.assertEqual(image.extension, "png")

    async def test_png_and_webp_are_recognised(self) -> None:
        for data, expected in ((PNG, ("image/png", "png")), (WEBP, ("image/webp", "webp"))):
            with self.subTest(extension=expected[1]):
                image = await _generate(_replying(_body(data)))
                self.assertEqual((image.mime_type, image.extension), expected)

    async def test_wrapped_base64_unpadded_base64_and_data_urls_are_accepted(self) -> None:
        encoded = _encoded(JPEG)
        wrapped = "\n".join(encoded[i : i + 20] for i in range(0, len(encoded), 20))
        without_padding = encoded.rstrip("=")
        with_charset = "data:image/jpeg;charset=utf-8;base64," + encoded
        for value in (wrapped, without_padding, with_charset, "data:image/jpeg;base64," + encoded):
            with self.subTest(value=value[:24]):
                image = await _generate(_replying({"data": [{"b64_json": value}]}))
                self.assertEqual(image.data, JPEG)

    async def test_filtered_placeholder_is_not_returned(self) -> None:
        # Every place a backend has been seen putting the signal, and every word
        # that means "withheld" in a finish reason.
        cases = [
            {"finish_reason": "CONTENT_FILTERED"},
            {"finishReason": "SAFETY"},
            {"finish_reason": "PROHIBITED_CONTENT"},
            {"finishReason": "BLOCKLIST"},
            {"finish_reason": ["SUCCESS", "SAFETY"]},
            # One field claims success; the other one is the truth.
            {"finish_reason": "SUCCESS", "finishReason": "CONTENT_FILTERED"},
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                await self._assert_fails(_replying(_body(JPEG, **extra)), REASON_FILTERED)

    async def test_filter_reason_at_the_top_level_of_the_body_is_honoured(self) -> None:
        body = {**_body(JPEG), "finish_reason": "CONTENT_FILTERED"}

        await self._assert_fails(_replying(body), REASON_FILTERED)

    async def test_other_finish_reasons_do_not_block_the_picture(self) -> None:
        image = await _generate(_replying(_body(JPEG, finish_reason="SUCCESS")))

        self.assertEqual(image.data, JPEG)

    async def test_bytes_that_only_look_like_a_header_are_not_a_picture(self) -> None:
        for data in (TINY_JPEG, b"\xff\xd8\xff" + b"<html>not a picture</html>" * 50):
            with self.subTest(size=len(data)):
                await self._assert_fails(_replying(_body(data)), REASON_UNAVAILABLE)

    async def test_upstream_error_is_reported_and_not_retried(self) -> None:
        for status in (400, 429, 502):
            with self.subTest(status=status):
                calls = 0

                async def handler(request: httpx.Request) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    return httpx.Response(status, json={"error": {"message": "x"}}, request=request)

                error = await self._assert_fails(handler, REASON_UNAVAILABLE)
                self.assertEqual(error.status, status)
                self.assertEqual(calls, 1)

    async def test_a_redirect_is_not_followed(self) -> None:
        calls: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(
                302, headers={"Location": "https://evil.example/picture.png"}, request=request
            )

        error = await self._assert_fails(handler, REASON_UNAVAILABLE)

        self.assertEqual(error.status, 302)
        self.assertEqual(calls, ["http://127.0.0.1:20131/v1/images/generations"])

    async def test_a_broken_backend_does_not_stop_the_chain(self) -> None:
        seen: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            seen.append(model)
            if model == "vendor/filtered":
                return httpx.Response(
                    200, json=_body(JPEG, finish_reason="CONTENT_FILTERED"), request=request
                )
            if model == "vendor/down":
                return httpx.Response(502, json={}, request=request)
            return httpx.Response(200, json=_body(JPEG), request=request)

        image = await _generate(
            handler, models=("vendor/filtered", "vendor/down", "vendor/working")
        )

        self.assertEqual(image.model, "vendor/working")
        self.assertEqual(seen, ["vendor/filtered", "vendor/down", "vendor/working"])

    async def test_the_chain_spends_one_daily_unit_not_one_per_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=1)

            async def failing(request: httpx.Request) -> httpx.Response:
                return httpx.Response(502, json={}, request=request)

            async with httpx.AsyncClient(transport=httpx.MockTransport(failing)) as client:
                generator = ImageGenerator(
                    base_url="http://127.0.0.1:20131/v1",
                    api_key="k",
                    models=("vendor/one", "vendor/two"),
                    budget=budget,
                    client=client,
                )
                with self.assertRaises(ImageError):
                    await generator.generate("a fox")

            self.assertEqual(budget.used, 1)

    async def test_chain_is_capped_and_fails_with_the_last_reason(self) -> None:
        seen: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content)["model"])
            return httpx.Response(
                200, json=_body(JPEG, finish_reason="CONTENT_FILTERED"), request=request
            )

        with self.assertRaises(ImageError) as caught:
            await _generate(handler, models=("a/1", "a/2", "a/3", "a/4", "a/5"))

        self.assertEqual(caught.exception.reason, REASON_FILTERED)
        self.assertEqual(len(seen), 3)

    async def test_timeout_is_reported_as_unavailable(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        await self._assert_fails(handler, REASON_UNAVAILABLE)

    async def test_malformed_answers_are_rejected(self) -> None:
        bodies: dict[str, object] = {
            "not json": "<html>bad gateway</html>",
            "no data": {},
            "empty data": {"data": []},
            "item is not an object": {"data": ["picture"]},
            "a link instead of the picture": {"data": [{"url": "https://example.com/a.png"}]},
            "empty picture": {"data": [{"b64_json": ""}]},
            "broken base64": {"data": [{"b64_json": "@@@not-base64@@@"}]},
            "not an image": _body(b"<html>not a picture</html>"),
            "a json array without the key": "[[],[],[],[]]",
        }
        for name, body in bodies.items():
            with self.subTest(name):
                await self._assert_fails(_replying(body), REASON_UNAVAILABLE)

    async def test_oversized_picture_is_rejected(self) -> None:
        with patch.object(images, "MAX_IMAGE_BYTES", 32):
            await self._assert_fails(_replying(_body()), REASON_UNAVAILABLE)

    async def test_oversized_answer_is_rejected(self) -> None:
        with patch.object(images, "_MAX_RESPONSE_BYTES", 16):
            await self._assert_fails(_replying(_body()), REASON_UNAVAILABLE)

    async def test_overlong_base64_is_rejected_before_it_is_normalised(self) -> None:
        # A body of many tiny pieces must cost nothing to reject: the length is
        # checked before the pieces are joined.
        body = {"data": [{"b64_json": "AA " * (images.MAX_IMAGE_BYTES)}]}
        with patch.object(images, "_MAX_RESPONSE_BYTES", 64 * 1024 * 1024):
            await self._assert_fails(_replying(body), REASON_UNAVAILABLE)

    async def test_exhausted_daily_budget_sends_nothing(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_body(), request=request)

        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=1)
            await _generate(handler, budget=budget)
            await self._assert_fails(handler, REASON_LIMIT, budget=budget)

        self.assertEqual(calls, 1)

    async def test_failed_request_still_spends_the_daily_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=1)
            await self._assert_fails(_replying({}, 502), REASON_UNAVAILABLE, budget=budget)
            await self._assert_fails(_replying(_body()), REASON_LIMIT, budget=budget)

    async def test_a_request_that_never_reached_the_gateway_is_refunded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=1)

            async def refuses(request: httpx.Request) -> httpx.Response:
                raise httpx.ConnectError("connection refused", request=request)

            await self._assert_fails(refuses, REASON_UNAVAILABLE, budget=budget)
            # Nothing was sent upstream, so the unit is back.
            self.assertEqual(budget.used, 0)

    async def test_an_answer_that_came_back_broken_stays_charged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=1)

            await self._assert_fails(_replying({}, 502), REASON_UNAVAILABLE, budget=budget)

            self.assertEqual(budget.used, 1)

    async def test_a_refused_picture_is_still_charged(self) -> None:
        # HTTP 200 with a filter reason: the gateway did the work, so the daily
        # unit stays spent even though nothing usable came back.
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=5)

            await self._assert_fails(
                _replying(_body(finish_reason="CONTENT_FILTERED")), REASON_FILTERED, budget=budget
            )

            self.assertEqual(budget.used, 1)

    async def test_an_answer_without_a_picture_is_still_charged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            budget = DailyRequestBudget(Path(tmp) / "image.json", provider="image", limit=5)

            await self._assert_fails(_replying({"data": []}), REASON_UNAVAILABLE, budget=budget)

            self.assertEqual(budget.used, 1)

    async def test_empty_description_is_refused_before_any_request(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_body(), request=request)

        with self.assertRaises(ValueError):
            await _generate(handler, prompt=" \n\t\ufeff\u200b")

        self.assertEqual(calls, 0)

    def test_only_https_or_loopback_endpoints_are_accepted(self) -> None:
        for base_url in ("https://router.example.com/v1", "http://localhost:20131/v1"):
            ImageGenerator(base_url=base_url, api_key="k", models="m")
        for base_url in (
            "http://router.example.com/v1",
            "ftp://127.0.0.1/v1",
            "127.0.0.1:20131",
            "http://127.0.0.1:20131/v1?x=1",
            "http://127.0.0.1:20131/v1#frag",
            "http://user:pw@127.0.0.1:20131/v1",
            "http://127.0.0.1:abc/v1",
        ):
            with self.subTest(base_url=base_url), self.assertRaises(ValueError):
                ImageGenerator(base_url=base_url, api_key="k", models="m")

    def test_key_model_and_timeout_are_required(self) -> None:
        base = {"base_url": "https://router.example.com/v1", "api_key": "k", "models": "m"}
        for override in (
            {"api_key": " "},
            {"api_key": "ключ"},
            {"models": ""},
            {"models": (" ", "")},
            {"timeout_seconds": 0},
            {"timeout_seconds": 181},
            {"size": "big"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                ImageGenerator(**{**base, **override})

    def test_models_may_be_given_as_a_comma_free_sequence(self) -> None:
        generator = ImageGenerator(
            base_url="https://router.example.com/v1",
            api_key="k",
            models=(" a ", "b", ""),
        )

        self.assertEqual(generator.models, ("a", "b"))
        self.assertEqual(generator.model, "a")


class PromptTests(unittest.TestCase):
    def test_control_characters_and_spacing_are_collapsed(self) -> None:
        self.assertEqual(clean_prompt("  a\x00red\n\n fox\t in snow "), "a red fox in snow")

    def test_invisible_formatting_characters_are_removed(self) -> None:
        # Zero-width joiners, bidi overrides, a BOM and C1 controls cannot be
        # shown to the user, so they must not reach a backend either.
        self.assertEqual(clean_prompt("a\u200b\u202e\ufeffb"), "ab")
        self.assertEqual(clean_prompt("a\ud800b"), "ab")
        # A C1 control separates words the way a newline does.
        self.assertEqual(clean_prompt("a\x9bb"), "a b")

    def test_long_description_is_capped(self) -> None:
        self.assertEqual(len(clean_prompt("лиса " * 1000)), MAX_PROMPT_CHARS - 1)
        self.assertEqual(clean_prompt("x" * 5000), "x" * MAX_PROMPT_CHARS)


class DailyAttemptLimiterTests(unittest.TestCase):
    def test_each_key_has_its_own_daily_allowance(self) -> None:
        limiter = DailyAttemptLimiter(2)

        self.assertEqual([limiter.reserve(1) for _ in range(3)], [True, True, False])
        self.assertTrue(limiter.reserve(2))

    def test_released_attempt_can_be_used_again(self) -> None:
        limiter = DailyAttemptLimiter(2)

        self.assertTrue(limiter.reserve(1))
        self.assertTrue(limiter.reserve(1))
        limiter.release(1)

        # Only the released attempt comes back; the other one stays spent.
        self.assertEqual([limiter.reserve(1), limiter.reserve(1)], [True, False])

    def test_allowance_returns_on_a_new_day(self) -> None:
        day = ["2026-12-11"]
        limiter = DailyAttemptLimiter(1, today=lambda: day[0])

        self.assertEqual([limiter.reserve(1), limiter.reserve(1)], [True, False])
        day[0] = "2026-12-12"

        self.assertTrue(limiter.reserve(1))

    def test_remaining_reports_what_is_left_without_spending_it(self) -> None:
        limiter = DailyAttemptLimiter(2)

        self.assertEqual(limiter.remaining(1), 2)
        self.assertTrue(limiter.reserve(1))
        self.assertEqual(limiter.remaining(1), 1)
        self.assertEqual(limiter.remaining(1), 1)

    def test_a_refund_after_midnight_does_not_create_an_extra_hour(self) -> None:
        day = ["2026-12-11"]
        limiter = DailyAttemptLimiter(1, today=lambda: day[0])

        self.assertTrue(limiter.reserve(1))
        day[0] = "2026-12-12"
        limiter.release(1)

        self.assertEqual([limiter.reserve(1), limiter.reserve(1)], [True, False])

    def test_limit_must_be_a_positive_integer(self) -> None:
        for limit in (0, -1, True, 1.5, float("nan"), "3", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                DailyAttemptLimiter(limit)


if __name__ == "__main__":
    unittest.main()
