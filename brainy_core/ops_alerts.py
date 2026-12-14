"""Owner alerts for critical events: search quota trouble and error spikes.

Delivery is a command that takes the message as its last argument
(``OPS_ALERT_COMMAND``, for example ``hermes send -t telegram:-100123``). Empty:
alerts are off. Alerts carry counts and provider names only, never user text.
A failed delivery is logged and swallowed: an alert must never break a reply.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Replies that tell a user "it did not work". A burst of them is an incident.
ERROR_SPIKE_KEYS = frozenset({"error_generic", "error_timeout", "web_unavailable"})
SEND_TIMEOUT_SECONDS = 30.0
MONTH_SECONDS = 40 * 24 * 3600.0


@dataclass(frozen=True, slots=True)
class AlertSettings:
    command: tuple[str, ...] = ()
    cooldown_seconds: float = 1800.0
    spike_threshold: int = 10
    spike_window_seconds: float = 600.0


class OpsAlerter:
    """Send one message per alert key per cooldown; never raise."""

    def __init__(
        self,
        settings: AlertSettings,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._last_sent: dict[str, float] = {}
        self._errors: deque[float] = deque()
        self._tasks: set[asyncio.Task[bool]] = set()

    @property
    def enabled(self) -> bool:
        return bool(self._settings.command)

    def _claim(self, key: str, cooldown: float) -> bool:
        """Reserve the right to send ``key`` now; False while it is cooling down."""

        now = self._clock()
        last = self._last_sent.get(key)
        if last is not None and now - last < cooldown:
            return False
        self._last_sent[key] = now
        return True

    async def send(self, key: str, text: str, *, cooldown: float | None = None) -> bool:
        """Deliver ``text`` unless ``key`` was sent within the cooldown."""

        if not self.enabled:
            return False
        if not self._claim(key, self._settings.cooldown_seconds if cooldown is None else cooldown):
            return False
        try:
            process = await asyncio.create_subprocess_exec(
                *self._settings.command,
                text,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                code = await asyncio.wait_for(process.wait(), timeout=SEND_TIMEOUT_SECONDS)
            except TimeoutError:
                process.kill()
                await process.wait()
                logger.warning("Ops alert delivery timed out key=%s", key)
                return False
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Ops alert delivery failed key=%s type=%s", key, type(exc).__name__)
            return False
        if code != 0:
            logger.warning("Ops alert delivery failed key=%s exit=%s", key, code)
            return False
        return True

    def fire(self, key: str, text: str, *, cooldown: float | None = None) -> None:
        """Schedule ``send`` without awaiting it; safe to call from any handler."""

        if not self.enabled:
            return
        try:
            task = asyncio.get_running_loop().create_task(self.send(key, text, cooldown=cooldown))
        except RuntimeError:
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def record_user_error(self, key: str) -> None:
        """Count a user-visible failure reply; alert when they come in a burst."""

        if not self.enabled or key not in ERROR_SPIKE_KEYS:
            return
        now = self._clock()
        window = self._settings.spike_window_seconds
        self._errors.append(now)
        while self._errors and now - self._errors[0] > window:
            self._errors.popleft()
        if len(self._errors) >= self._settings.spike_threshold:
            self.fire(
                "error_spike",
                f"🔴 Brainy: {len(self._errors)} ответов с ошибкой за "
                f"{int(window // 60)} мин. Лог: ~/Library/Logs/Brainy/bot.err.log",
            )

    def quota_event(self, event: str, month: str, detail: str = "") -> None:
        """Search quota trouble, at most once per month per event and detail."""

        messages = {
            "warn": "🟡 Brainy: веб-поиск, использовано {detail} месячной квоты.",
            "failed": "🔴 Brainy: провайдер веб-поиска «{detail}» отключён до конца месяца: "
            "ключ не принят.",
            "disabled": "🔴 Brainy: веб-поиск выключен до конца месяца. Квоты всех "
            "провайдеров исчерпаны или ключи отклонены.",
        }
        text = messages[event].format(detail=detail)
        self.fire(f"quota:{event}:{month}:{detail}", text, cooldown=MONTH_SECONDS)


def parse_command(raw: str | None) -> tuple[str, ...]:
    return tuple(shlex.split(raw)) if raw and raw.strip() else ()


_alerter = OpsAlerter(AlertSettings())


def configure(settings: AlertSettings) -> OpsAlerter:
    """Install the process-wide alerter (called once at startup)."""

    global _alerter
    _alerter = OpsAlerter(settings)
    return _alerter


def get_alerter() -> OpsAlerter:
    return _alerter
