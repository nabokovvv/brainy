"""Environment-backed configuration without import-time validation or I/O."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping


class ConfigurationError(ValueError):
    """Raised when an explicitly enabled runtime feature is misconfigured."""


def _env_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Invalid boolean value: {value!r}")


def _env_list(value: str | None) -> tuple[str, ...]:
    """Split a comma- or whitespace-separated setting, dropping empty entries."""

    if not value:
        return ()
    parts = [part.strip() for part in value.replace("\n", ",").split(",")]
    return tuple(part for part in parts if part)


def _env_float(value: str | None, *, default: float, name: str) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc


def _env_int(value: str | None, *, default: int, name: str) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc


def _env_chat_ids(value: str | None, *, name: str) -> tuple[int, ...]:
    """Telegram chat ids, comma-separated: a user id for a DM, -100... for a channel."""

    ids: list[int] = []
    for item in _env_list(value):
        try:
            ids.append(int(item))
        except ValueError as exc:
            raise ConfigurationError(f"{name} must be Telegram chat ids") from exc
    return tuple(ids)


def _optional_env(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


@dataclass(frozen=True)
class Settings:
    telegram_token: str | None
    llm_client: str
    omnirouter_base_url: str
    omnirouter_api_key: str | None
    omnirouter_model: str
    omnirouter_timeout_seconds: float
    omnirouter_context_tokens: int
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    ollama_context_tokens: int
    document_llm: str
    image_models: tuple[str, ...]
    image_timeout_seconds: float
    image_size: str
    image_daily_limit: int
    image_user_daily_limit: int
    # A file the model writes is built in memory and sent as a document. Off
    # turns the send_file tool off entirely; the chat answer is unaffected.
    file_output_enabled: bool
    whisper_model: str
    whisper_backend: str
    whisper_cpp_executable: str
    whisper_cpp_model: str
    whisper_cpp_ffmpeg: str
    rumble_python: str
    rumble_script: str
    stt_cloud_model: str
    web_enabled_default: bool
    web_agent_enabled: bool
    search_backend: str
    search_fallback_backend: str
    search_quota_state_path: str
    brave_search_api_key: str | None
    brave_search_monthly_limit: int
    tavily_api_key: str | None
    tavily_monthly_limit: int
    serpapi_api_key: str | None
    serpapi_monthly_limit: int
    omnirouter_search_monthly_limit: int
    # Self-hosted SearXNG asked before the paid rotation; empty = off.
    searxng_url: str
    searxng_min_results: int
    search_cache_hours: float
    user_settings_path: str
    # Access codes sold outside the bot. Off: everyone has everything (the old
    # behaviour). On: a chat without a live code gets the free mode.
    access_codes_enabled: bool
    access_db_path: str
    # Reminders the user sets in the chat. Their text is kept on disk until the
    # task is deleted. Off: no tool, no /tasks, nothing stored.
    tasks_enabled: bool
    tasks_db_path: str
    # Where /feedback lands: the owner's DM and/or a channel the bot can post in.
    # Empty: no /feedback command at all.
    feedback_chat_ids: tuple[int, ...]
    # Owner alerts (search quota, error bursts). A command that gets the message
    # as its last argument, e.g. "hermes send -t telegram:-100123". Empty: off.
    ops_alert_command: str
    ops_alert_cooldown_seconds: int
    ops_alert_error_threshold: int
    ops_alert_error_window_seconds: int
    # A weekly aggregate usage report to the owner (through OPS_ALERT_COMMAND).
    # Only counters and week-scoped pseudonymous tags are stored; see
    # brainy_core/weekly_analytics.py.
    weekly_report_enabled: bool
    analytics_db_path: str
    analytics_key_path: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        return cls(
            telegram_token=_optional_env(source.get("TELEGRAM_TOKEN")),
            llm_client=source.get("LLM_CLIENT", "ollama").strip().lower(),
            omnirouter_base_url=source.get("OMNIROUTER_BASE_URL", "http://127.0.0.1:20131/v1")
            .strip()
            .rstrip("/"),
            omnirouter_api_key=_optional_env(source.get("OMNIROUTER_API_KEY")),
            omnirouter_model=source.get("OMNIROUTER_MODEL", "brainy-chat").strip(),
            omnirouter_timeout_seconds=_env_float(
                source.get("OMNIROUTER_TIMEOUT"),
                default=60.0,
                name="OMNIROUTER_TIMEOUT",
            ),
            omnirouter_context_tokens=_env_int(
                source.get("OMNIROUTER_CONTEXT_TOKENS"),
                default=65_536,
                name="OMNIROUTER_CONTEXT_TOKENS",
            ),
            ollama_base_url=source.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            .strip()
            .rstrip("/"),
            # Exact tag confirmed on the target Mac mini.
            ollama_model=source.get(
                "OLLAMA_MODEL", source.get("FAST_REPLY_MODEL", "gemma4:e2b")
            ).strip(),
            ollama_timeout_seconds=_env_float(
                source.get("OLLAMA_TIMEOUT"), default=120.0, name="OLLAMA_TIMEOUT"
            ),
            ollama_context_tokens=_env_int(
                source.get("OLLAMA_CONTEXT_TOKENS"),
                default=65_536,
                name="OLLAMA_CONTEXT_TOKENS",
            ),
            # Owner decision: uploaded files go to the same provider as chat
            # messages, which gives the full text budget and better answers.
            # "local" keeps the text on the machine and answers with the local model.
            document_llm=source.get("DOCUMENT_LLM", "chat").strip().lower(),
            # Empty keeps image generation off. The value is a comma-separated
            # list of image model ids the OmniRouter key may call, tried in order;
            # the code never branches on their names.
            image_models=_env_list(source.get("IMAGE_MODELS") or source.get("IMAGE_MODEL", "")),
            # Empty lets each backend use its own default size.
            image_size=source.get("IMAGE_SIZE", "").strip(),
            image_timeout_seconds=_env_float(
                source.get("IMAGE_TIMEOUT"), default=90.0, name="IMAGE_TIMEOUT"
            ),
            image_daily_limit=_env_int(
                source.get("IMAGE_DAILY_LIMIT"), default=200, name="IMAGE_DAILY_LIMIT"
            ),
            file_output_enabled=_env_bool(source.get("FILE_OUTPUT_ENABLED"), default=True),
            image_user_daily_limit=_env_int(
                source.get("IMAGE_USER_DAILY_LIMIT"),
                default=5,
                name="IMAGE_USER_DAILY_LIMIT",
            ),
            whisper_model=source.get("WHISPER_MODEL", "base").strip(),
            # The deployed Mac mini has a locally managed whisper.cpp large-v3 model.
            # Keep the Python implementation as an explicit development override so a
            # bot started without a dotenv loader does not silently select it.
            whisper_backend=source.get("WHISPER_BACKEND", "cpp").strip().lower(),
            whisper_cpp_executable=source.get(
                "WHISPER_CPP_EXECUTABLE", "/opt/homebrew/bin/whisper-cli"
            ).strip(),
            whisper_cpp_model=source.get(
                "WHISPER_CPP_MODEL",
                "~/Library/Application Support/Brainy/models/whisper/ggml-large-v3.bin",
            ).strip(),
            whisper_cpp_ffmpeg=source.get("WHISPER_CPP_FFMPEG", "/opt/homebrew/bin/ffmpeg").strip(),
            rumble_python=source.get(
                "RUMBLE_PYTHON", "~/services/stt-rumble/.venv/bin/python"
            ).strip(),
            rumble_script=source.get(
                "RUMBLE_SCRIPT", "~/services/stt-rumble/transcribe.py"
            ).strip(),
            stt_cloud_model=source.get("STT_CLOUD_MODEL", "groq/whisper-large-v3-turbo").strip(),
            web_enabled_default=_env_bool(source.get("WEB_ENABLED_DEFAULT"), default=False),
            # Web ON lets the model choose when to search. Set to false to return
            # to the fixed search-then-answer pipeline without a code rollback.
            web_agent_enabled=_env_bool(source.get("WEB_AGENT_ENABLED"), default=True),
            search_backend=source.get("SEARCH_BACKEND", "disabled").strip().lower(),
            search_fallback_backend=source.get("SEARCH_FALLBACK_BACKEND", "disabled")
            .strip()
            .lower(),
            search_quota_state_path=source.get(
                "SEARCH_QUOTA_STATE_PATH", "~/.local/state/brainy/search_quota.json"
            ).strip(),
            brave_search_api_key=_optional_env(source.get("BRAVE_SEARCH_API_KEY")),
            brave_search_monthly_limit=_env_int(
                source.get("BRAVE_SEARCH_MONTHLY_LIMIT"),
                default=900,
                name="BRAVE_SEARCH_MONTHLY_LIMIT",
            ),
            tavily_api_key=_optional_env(source.get("TAVILY_API_KEY")),
            tavily_monthly_limit=_env_int(
                source.get("TAVILY_MONTHLY_LIMIT"), default=900, name="TAVILY_MONTHLY_LIMIT"
            ),
            serpapi_api_key=_optional_env(source.get("SERPAPI_API_KEY")),
            serpapi_monthly_limit=_env_int(
                source.get("SERPAPI_MONTHLY_LIMIT"), default=200, name="SERPAPI_MONTHLY_LIMIT"
            ),
            omnirouter_search_monthly_limit=_env_int(
                source.get("OMNIROUTER_SEARCH_MONTHLY_LIMIT"),
                default=1000,
                name="OMNIROUTER_SEARCH_MONTHLY_LIMIT",
            ),
            searxng_url=(source.get("SEARXNG_URL") or "").strip(),
            searxng_min_results=_env_int(
                source.get("SEARXNG_MIN_RESULTS"), default=3, name="SEARXNG_MIN_RESULTS"
            ),
            search_cache_hours=_env_float(
                source.get("SEARCH_CACHE_HOURS"), default=6.0, name="SEARCH_CACHE_HOURS"
            ),
            user_settings_path=source.get(
                "USER_SETTINGS_PATH", "~/.local/state/brainy/settings.sqlite3"
            ).strip(),
            access_codes_enabled=_env_bool(source.get("ACCESS_CODES_ENABLED"), default=False),
            access_db_path=source.get(
                "ACCESS_DB_PATH", "~/.local/state/brainy/access.sqlite3"
            ).strip(),
            tasks_enabled=_env_bool(source.get("TASKS_ENABLED"), default=False),
            tasks_db_path=source.get(
                "TASKS_DB_PATH", "~/.local/state/brainy/tasks.sqlite3"
            ).strip(),
            feedback_chat_ids=_env_chat_ids(
                source.get("FEEDBACK_CHAT_ID"), name="FEEDBACK_CHAT_ID"
            ),
            ops_alert_command=(source.get("OPS_ALERT_COMMAND") or "").strip(),
            ops_alert_cooldown_seconds=_env_int(
                source.get("OPS_ALERT_COOLDOWN_SECONDS"),
                default=1800,
                name="OPS_ALERT_COOLDOWN_SECONDS",
            ),
            ops_alert_error_threshold=_env_int(
                source.get("OPS_ALERT_ERROR_THRESHOLD"),
                default=10,
                name="OPS_ALERT_ERROR_THRESHOLD",
            ),
            ops_alert_error_window_seconds=_env_int(
                source.get("OPS_ALERT_ERROR_WINDOW_SECONDS"),
                default=600,
                name="OPS_ALERT_ERROR_WINDOW_SECONDS",
            ),
            weekly_report_enabled=_env_bool(source.get("WEEKLY_REPORT_ENABLED"), default=False),
            analytics_db_path=source.get(
                "ANALYTICS_DB_PATH", "~/.local/state/brainy/analytics.sqlite3"
            ).strip(),
            analytics_key_path=source.get(
                "ANALYTICS_KEY_PATH", "~/.local/state/brainy/analytics.key"
            ).strip(),
        )

    def validate(self, *, require_telegram: bool = False, require_web: bool | None = None) -> None:
        """Validate only features that will actually be used by this process."""

        errors: list[str] = []
        if require_telegram and not self.telegram_token:
            errors.append("TELEGRAM_TOKEN is required to run the Telegram bot")

        if self.llm_client not in {"omnirouter", "ollama"}:
            errors.append("LLM_CLIENT must be 'omnirouter' or 'ollama'")
        if self.llm_client == "omnirouter":
            if not self.omnirouter_api_key:
                errors.append("OMNIROUTER_API_KEY is required for OmniRouter inference")
            if not (
                self.omnirouter_base_url.startswith("https://")
                or self.omnirouter_base_url.startswith("http://127.0.0.1:")
                or self.omnirouter_base_url.startswith("http://localhost:")
            ):
                errors.append("OMNIROUTER_BASE_URL must use HTTPS or a loopback HTTP address")
            if not self.omnirouter_model:
                errors.append("OMNIROUTER_MODEL must be non-empty")
            if not 0 < self.omnirouter_timeout_seconds <= 120:
                errors.append("OMNIROUTER_TIMEOUT must be between 0 and 120 seconds")
            if not 1 <= self.omnirouter_context_tokens <= 65536:
                errors.append("OMNIROUTER_CONTEXT_TOKENS must be between 1 and 65536")

        if not self.ollama_base_url:
            errors.append("OLLAMA_BASE_URL must be non-empty")
        if not self.ollama_model:
            errors.append("OLLAMA_MODEL must be non-empty")

        if not 0 < self.ollama_timeout_seconds <= 120:
            errors.append("OLLAMA_TIMEOUT must be between 0 and 120 seconds")
        if not 1 <= self.ollama_context_tokens <= 65536:
            errors.append("OLLAMA_CONTEXT_TOKENS must be between 1 and 65536")
        if self.document_llm not in {"local", "chat"}:
            errors.append("DOCUMENT_LLM must be 'local' or 'chat'")
        if self.image_models:
            if not self.omnirouter_api_key:
                errors.append("IMAGE_MODEL requires OMNIROUTER_API_KEY")
            if not (
                self.omnirouter_base_url.startswith("https://")
                or self.omnirouter_base_url.startswith("http://127.0.0.1:")
                or self.omnirouter_base_url.startswith("http://localhost:")
            ):
                errors.append("IMAGE_MODEL requires an HTTPS or loopback OMNIROUTER_BASE_URL")
            if not 0 < self.image_timeout_seconds <= 180:
                errors.append("IMAGE_TIMEOUT must be between 0 and 180 seconds")
            if self.image_size and not re.fullmatch(r"\d{2,5}x\d{2,5}", self.image_size):
                errors.append("IMAGE_SIZE must look like 1024x1024")
            if self.image_daily_limit < 1:
                errors.append("IMAGE_DAILY_LIMIT must be positive")
            if self.image_user_daily_limit < 1:
                errors.append("IMAGE_USER_DAILY_LIMIT must be positive")
        if not self.whisper_model.strip():
            errors.append("WHISPER_MODEL must be non-empty")
        if not self.user_settings_path.strip():
            errors.append("USER_SETTINGS_PATH must be non-empty")
        if self.access_codes_enabled and not self.access_db_path:
            errors.append("ACCESS_DB_PATH must be non-empty when ACCESS_CODES_ENABLED is on")
        if self.tasks_enabled and not self.tasks_db_path:
            errors.append("TASKS_DB_PATH must be non-empty when TASKS_ENABLED is on")
        if self.whisper_backend not in {"python", "cpp", "rumble", "cloud"}:
            errors.append("WHISPER_BACKEND must be 'python', 'cpp', 'rumble' or 'cloud'")
        if self.whisper_backend in {"rumble", "cloud"} and not (
            self.rumble_python and self.rumble_script
        ):
            errors.append("RUMBLE_PYTHON and RUMBLE_SCRIPT must be non-empty")
        if self.whisper_backend == "cloud":
            if not self.omnirouter_api_key:
                errors.append("OMNIROUTER_API_KEY is required for WHISPER_BACKEND=cloud")
            if not self.stt_cloud_model:
                errors.append("STT_CLOUD_MODEL must be non-empty")
        if self.whisper_backend in {"cpp", "rumble", "cloud"}:
            if not self.whisper_cpp_executable:
                errors.append("WHISPER_CPP_EXECUTABLE must be non-empty")
            if not self.whisper_cpp_model:
                errors.append("WHISPER_CPP_MODEL must be non-empty")
            if not self.whisper_cpp_ffmpeg:
                errors.append("WHISPER_CPP_FFMPEG must be non-empty")

        web_required = self.web_enabled_default if require_web is None else require_web
        if self.search_backend not in {"disabled", "rotation"}:
            errors.append("SEARCH_BACKEND must be 'disabled' or 'rotation'")
        if self.search_fallback_backend not in {"disabled"}:
            errors.append("SEARCH_FALLBACK_BACKEND must be 'disabled'")
        if (
            self.search_fallback_backend == self.search_backend
            and self.search_backend != "disabled"
        ):
            errors.append("SEARCH_FALLBACK_BACKEND must differ from SEARCH_BACKEND")
        limits = (
            ("BRAVE_SEARCH_MONTHLY_LIMIT", self.brave_search_monthly_limit),
            ("TAVILY_MONTHLY_LIMIT", self.tavily_monthly_limit),
            ("SERPAPI_MONTHLY_LIMIT", self.serpapi_monthly_limit),
        )
        for name, limit in limits:
            if limit < 1:
                errors.append(f"{name} must be positive")
        if web_required and self.search_backend != "rotation":
            errors.append("Web search requires SEARCH_BACKEND=rotation")
        if self.searxng_url and not self.searxng_url.startswith(("http://", "https://")):
            errors.append("SEARXNG_URL must start with http:// or https://")
        if self.searxng_min_results < 1:
            errors.append("SEARXNG_MIN_RESULTS must be positive")
        if self.search_cache_hours < 0:
            errors.append("SEARCH_CACHE_HOURS must not be negative")
        if self.weekly_report_enabled:
            if not self.ops_alert_command:
                errors.append("WEEKLY_REPORT_ENABLED needs OPS_ALERT_COMMAND to deliver the report")
            if not self.analytics_db_path or not self.analytics_key_path:
                errors.append("ANALYTICS_DB_PATH and ANALYTICS_KEY_PATH must be non-empty")
        if web_required and not any(
            (self.brave_search_api_key, self.tavily_api_key, self.serpapi_api_key, self.searxng_url)
        ):
            errors.append("Web search requires at least one search provider API key")

        if errors:
            raise ConfigurationError("; ".join(errors))


SETTINGS = Settings.from_env()

# Runtime constants consumed by the Telegram adapter.
TELEGRAM_TOKEN = SETTINGS.telegram_token
OLLAMA_BASE_URL = SETTINGS.ollama_base_url
OLLAMA_MODEL = SETTINGS.ollama_model
OLLAMA_TIMEOUT = SETTINGS.ollama_timeout_seconds
OLLAMA_CONTEXT_TOKENS = SETTINGS.ollama_context_tokens
DOCUMENT_LLM = SETTINGS.document_llm
WHISPER_MODEL = SETTINGS.whisper_model
WHISPER_BACKEND = SETTINGS.whisper_backend
WHISPER_CPP_EXECUTABLE = SETTINGS.whisper_cpp_executable
WHISPER_CPP_MODEL = SETTINGS.whisper_cpp_model
WHISPER_CPP_FFMPEG = SETTINGS.whisper_cpp_ffmpeg
RUMBLE_PYTHON = SETTINGS.rumble_python
RUMBLE_SCRIPT = SETTINGS.rumble_script
STT_CLOUD_MODEL = SETTINGS.stt_cloud_model

# Dormant research defaults. These utilities are not imported by the fast runtime;
# Stage 2 will replace module globals with injected adapter settings.
CUSTOM_USER_AGENT = "BrainyBot/1.0 (https://askbrainy.com)"
P279_MAX_DEPTH = 1
HIGH_PRIORITY_WEIGHT = 1000
MEDIUM_PRIORITY_WEIGHT = 100
LOW_PRIORITY_WEIGHT = 10
SCIENTIFIC_TERM_BOOST = 1.2
ENTITY_SEARCH_LIMIT = 10
MIN_SITELINKS_LOW_PRIORITY = 5
MIN_SITELINKS_THRESHOLD = 3
