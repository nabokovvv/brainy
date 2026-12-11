"""Text-to-image through an OpenAI-compatible ``/images/generations`` endpoint.

Tries the configured models in order and stops at the first real picture. Every
attempt spends upstream quota, so the chain is short, bounded and never repeats
the same model: a filtered or broken backend is evidence about that backend, not
about the next one.

Nothing the backend says is trusted:

- HTTP 200 is not a picture. A filtered request can come back as a placeholder
  frame, so every finish reason in the answer is checked, in the item and at the
  top level of the body, and the bytes have to look like an image of a plausible
  size;
- a returned URL is never fetched: the bot would be requesting an address chosen
  by the upstream, and redirects are not followed for the same reason;
- the body is capped before parsing and the base64 text is capped before it is
  normalised, so a hostile answer costs bounded memory instead of the process.

Pixels are not inspected: a placeholder that arrives with no filter marker at
all would still be delivered.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import httpx

from brainy_core.providers.remote import DailyRequestBudget

REASON_FILTERED = "filtered"
REASON_LIMIT = "limit"
REASON_UNAVAILABLE = "unavailable"

MAX_PROMPT_CHARS = 1000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# A legit 8 MiB picture is about 11.2 MiB of base64 plus the JSON around it.
_MAX_RESPONSE_BYTES = 12 * 1024 * 1024
# The smallest real picture the backends return is far above this; a few bytes
# that merely start with a JPEG magic are not an image.
_MIN_IMAGE_BYTES = 1024
_DEFAULT_ATTEMPTS = 3
_FILTERED_MARKERS = ("filter", "safety", "prohibit", "blocklist", "blocked", "block", "violat")
_DATA_URL_PREFIX = re.compile(r"^data:image/[a-z0-9.+-]*(?:;[a-z0-9=-]+)*;base64,", re.I)
_WHITESPACE = re.compile(r"\s+")


class ImageError(RuntimeError):
    """A picture that could not be produced, with a fixed, content-free reason."""

    REASONS = frozenset({REASON_FILTERED, REASON_LIMIT, REASON_UNAVAILABLE})

    def __init__(self, reason: str, status: int | None = None) -> None:
        if reason not in self.REASONS:
            raise ValueError(f"unknown image error reason: {reason}")
        super().__init__(reason)
        self.reason = reason
        self.status = status


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes
    mime_type: str
    extension: str
    model: str
    latency_ms: float


def clean_prompt(text: str) -> str:
    """Drop control, format and surrogate characters, collapse whitespace, cap the length."""

    parts: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category == "Cc":
            # A control character separates words; a zero-width one does not.
            parts.append(" ")
        elif category in {"Cf", "Cs", "Co"}:
            continue
        else:
            parts.append(char)
    kept = "".join(parts)
    cleaned = _WHITESPACE.sub(" ", kept).strip()
    return cleaned[:MAX_PROMPT_CHARS].rstrip()


def _image_type(data: bytes) -> tuple[str, str] | None:
    """The type, when the bytes open *and* close like an image of that type.

    A header alone is cheap to fake: HTML that merely starts with the JPEG magic
    would otherwise be delivered as a photo.
    """

    if data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"):
        return "image/jpeg", "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in data[-64:].rstrip(b"\x00"):
        return "image/png", "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP" and len(data) >= 1024:
        return "image/webp", "webp"
    return None


def _utc_day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class DailyAttemptLimiter:
    """Attempt counter per key (a user id or a chat id) for one UTC day.

    Kept in memory on purpose: it holds ids only for the current day and a
    restart resets it. The persisted daily budget of the generator is the hard
    ceiling on upstream requests.
    """

    def __init__(self, limit: int, *, today=_utc_day) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("a positive daily attempt limit is required")
        self._limit = limit
        self._today = today
        self._day = ""
        self._used: dict[int, int] = {}

    def reserve(self, key: int) -> bool:
        self._roll()
        used = self._used.get(key, 0)
        if used >= self._limit:
            return False
        self._used[key] = used + 1
        return True

    def release(self, key: int) -> None:
        """Give back an attempt that never reached the image service."""

        self._roll()
        used = self._used.get(key, 0)
        if used > 1:
            self._used[key] = used - 1
        else:
            self._used.pop(key, None)

    def remaining(self, key: int) -> int:
        """Attempts the key has left today; used to decide whether to offer the tool."""

        self._roll()
        return max(0, self._limit - self._used.get(key, 0))

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._used.clear()


class ImageGenerator:
    """Generate one picture per call, trying the configured models in order."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        models: Sequence[str] | str,
        budget: DailyRequestBudget | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 90.0,
        size: str = "",
    ) -> None:
        parsed = urlparse(base_url)
        is_loopback_http = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}
        if (
            (parsed.scheme != "https" and not is_loopback_http)
            or not parsed.netloc
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("image base_url must use HTTPS or loopback HTTP")
        # Accessing .port raises on a malformed one; do it here, not after a budget
        # unit has already been spent on a request that can never leave.
        _ = parsed.port
        if parsed.username or parsed.password:
            raise ValueError("image base_url must not carry credentials")
        if not api_key.strip():
            raise ValueError("image API key must be non-empty")
        try:
            api_key.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError("image API key must be ASCII") from None
        ordered = [models] if isinstance(models, str) else list(models)
        cleaned = [model.strip() for model in ordered if model and model.strip()]
        if not cleaned:
            raise ValueError("at least one image model is required")
        if size and not re.fullmatch(r"\d{2,5}x\d{2,5}", size):
            raise ValueError("image size must look like 1024x1024")
        if isinstance(timeout_seconds, bool) or not 0 < timeout_seconds <= 180:
            raise ValueError("image timeout must be between 0 and 180 seconds")
        self._url = f"{base_url.rstrip('/')}/images/generations"
        self._headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        self._models = tuple(cleaned)
        self._budget = budget
        self._client = client
        self._owns_client = client is None
        self._timeout_seconds = float(timeout_seconds)
        self._timeout = httpx.Timeout(
            self._timeout_seconds, connect=min(self._timeout_seconds, 5.0)
        )
        self._size = size
        self._closed = False

    @property
    def model(self) -> str:
        return self._models[0]

    @property
    def models(self) -> tuple[str, ...]:
        return self._models

    async def generate(self, prompt: str) -> GeneratedImage:
        prompt = clean_prompt(prompt)
        if not prompt:
            raise ValueError("image prompt must be non-empty")
        if self._budget is not None and not self._budget.reserve():
            raise ImageError(REASON_LIMIT)

        started = time.monotonic()
        last_reason = REASON_UNAVAILABLE
        last_status: int | None = None
        deadline = started + self._timeout_seconds
        for model in self._models[:_DEFAULT_ATTEMPTS]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                image = await self._attempt(model, prompt, started, remaining)
            except ImageError as exc:
                last_reason, last_status = exc.reason, exc.status
                # A filtered backend may be the one that is broken, so a second
                # model still gets a chance; the chain is what stops the spending.
                continue
            return image
        if last_status is None and self._budget is not None:
            # No backend ever answered: the gateway was unreachable or timed out,
            # so the daily unit bought nothing. An answer that came back broken
            # or refused still spent upstream work and stays charged.
            self._budget.refund()
        raise ImageError(last_reason, last_status)

    async def _attempt(
        self, model: str, prompt: str, started: float, timeout: float
    ) -> GeneratedImage:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": 1,
            "response_format": "b64_json",
        }
        # An explicit size is a per-provider quirk (some reject the field), so it
        # is only sent when the operator set one.
        if self._size:
            payload["size"] = self._size
        try:
            body = json.dumps(payload).encode("utf-8")
        except (UnicodeEncodeError, ValueError):
            raise ImageError(REASON_UNAVAILABLE) from None

        try:
            async with asyncio.timeout(timeout):
                status, raw = await self._post(body, timeout)
        except (TimeoutError, httpx.RequestError, httpx.HTTPError):
            raise ImageError(REASON_UNAVAILABLE) from None
        if status != 200 or raw is None:
            raise ImageError(REASON_UNAVAILABLE, status)

        # The gateway answered with 200, so the daily unit bought upstream work
        # whatever the body turns out to be: every failure from here on is
        # re-raised with status 200 and is therefore not refunded.
        try:
            body, item = _first_item(raw)
            if _was_filtered(body, item):
                raise ImageError(REASON_FILTERED)
            data = _decode_image(item.get("b64_json"))
            image_type = _image_type(data)
            if image_type is None or len(data) < _MIN_IMAGE_BYTES:
                raise ImageError(REASON_UNAVAILABLE)
        except ImageError as exc:
            raise ImageError(exc.reason, 200) from None
        mime_type, extension = image_type
        return GeneratedImage(
            data=data,
            mime_type=mime_type,
            extension=extension,
            model=model,
            latency_ms=(time.monotonic() - started) * 1000,
        )

    async def _post(self, body: bytes, timeout: float) -> tuple[int, bytes | None]:
        """Return the status and the body; the body is ``None`` when it is over the cap."""

        async with self._client_or_create().stream(
            "POST",
            self._url,
            headers={**self._headers, "Content-Type": "application/json"},
            content=body,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
            follow_redirects=False,
        ) as response:
            if response.status_code != 200:
                return response.status_code, b""
            chunks: list[bytes] = []
            size = 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > _MAX_RESPONSE_BYTES:
                    return 200, None
                chunks.append(chunk)
            return 200, b"".join(chunks)

    async def aclose(self) -> None:
        self._closed = True
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    def _client_or_create(self) -> httpx.AsyncClient:
        if self._closed:
            raise RuntimeError("image generator is closed")
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client


def _first_item(raw: bytes) -> tuple[Mapping[str, Any] | None, Mapping[str, Any]]:
    """Parse the answer once and return the body and its first item."""

    # Cheap containment check first: a body without this key cannot carry a
    # picture, and parsing megabytes of nested JSON for nothing is the expensive
    # way to find out.
    if b'"b64_json"' not in raw:
        raise ImageError(REASON_UNAVAILABLE)
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        raise ImageError(REASON_UNAVAILABLE) from None
    body = parsed if isinstance(parsed, Mapping) else None
    items = body.get("data") if body is not None else None
    if not isinstance(items, list) or not items or not isinstance(items[0], Mapping):
        raise ImageError(REASON_UNAVAILABLE)
    return body, items[0]


def _was_filtered(body: Mapping[str, Any] | None, item: Mapping[str, Any]) -> bool:
    """True when any finish reason in the answer says the picture was withheld."""

    reasons: list[object] = [
        item.get("finish_reason"),
        item.get("finishReason"),
        item.get("finish_reasons"),
    ]
    if body is not None:
        reasons.extend(body.get(key) for key in ("finish_reason", "finishReason", "finish_reasons"))
    for reason in reasons:
        values = reason if isinstance(reason, (list, tuple)) else [reason]
        for value in values:
            if not isinstance(value, str):
                continue
            lowered = value.lower()
            if any(marker in lowered for marker in _FILTERED_MARKERS):
                return True
    return False


def _decode_image(encoded: object) -> bytes:
    # Only inline data is accepted: a returned URL would have to be fetched by the
    # bot, which is a request to an address chosen by the upstream.
    if not isinstance(encoded, str) or not encoded:
        raise ImageError(REASON_UNAVAILABLE)
    encoded = _DATA_URL_PREFIX.sub("", encoded.strip())
    # Bound the text before touching it: splitting a hostile megabyte string into
    # millions of pieces is what actually costs memory.
    if len(encoded) > MAX_IMAGE_BYTES * 4 // 3 + 8:
        raise ImageError(REASON_UNAVAILABLE)
    encoded = "".join(encoded.split())
    if not encoded:
        raise ImageError(REASON_UNAVAILABLE)
    # Some backends omit the padding; base64 needs it to decode strictly.
    missing = -len(encoded) % 4
    if missing:
        encoded += "=" * missing
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError(REASON_UNAVAILABLE) from None
    if len(data) < _MIN_IMAGE_BYTES or len(data) > MAX_IMAGE_BYTES:
        raise ImageError(REASON_UNAVAILABLE)
    return data
