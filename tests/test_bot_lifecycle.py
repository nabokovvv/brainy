from __future__ import annotations

import asyncio
import base64
import importlib
import sys
import threading
import time
import types
import dataclasses
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from brainy_core.tool_agent import MAX_FILE_OUTPUT_TOKENS
from brainy_core import (
    ChatMessage,
    ChatResult,
    ChatStreamEvent,
    ProviderModel,
    RouteIntent,
    ToolCall,
)
from brainy_core.image_tool import TOOL_GENERATE_IMAGE as IMAGE_TOOL
from brainy_core.documents import ExtractedDocument
from brainy_core.images import DailyAttemptLimiter, GeneratedImage, ImageError
from brainy_core.scheduling import StablePriorityQueue


class _DummyTelegramObject:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        for key, value in kwargs.items():
            setattr(self, key, value)


class _DummyFilter:
    def __and__(self, other: object) -> "_DummyFilter":
        return self

    def __invert__(self) -> "_DummyFilter":
        return self


class _TelegramError(Exception):
    pass


class _StubInputFile:
    """Stands in for telegram.InputFile, including its one-shot nature.

    python-telegram-bot reads the underlying file object when it sends it, and a
    second send of the same object fails inside the library. The stub raises the
    same way so a reused file cannot pass the tests.
    """

    def __init__(self, file: object, filename: str = "") -> None:
        self.file = file
        self.filename = filename
        self.consumed = False

    def consume(self) -> None:
        if self.consumed:
            raise AttributeError("'InputFile' object has no attribute 'seek'")
        self.consumed = True


class _ForbiddenError(Exception):
    """Stands in for telegram.error.Forbidden: permanent, not a transport blip."""


def _load_bot_with_telegram_stub():
    telegram = types.ModuleType("telegram")
    telegram.__path__ = []
    telegram.BotCommand = _DummyTelegramObject
    telegram.ForceReply = _DummyTelegramObject
    telegram.InlineKeyboardButton = _DummyTelegramObject
    telegram.InlineKeyboardMarkup = _DummyTelegramObject
    telegram.InputFile = _StubInputFile
    telegram.LinkPreviewOptions = _DummyTelegramObject
    telegram.MessageEntity = _DummyTelegramObject
    telegram.Update = type("Update", (), {"ALL_TYPES": object()})

    telegram_helpers = types.ModuleType("telegram.helpers")
    telegram_helpers.escape_markdown = lambda text, *args, **kwargs: text
    telegram.helpers = telegram_helpers

    telegram_ext = types.ModuleType("telegram.ext")
    telegram_ext.Application = _DummyTelegramObject
    telegram_ext.CallbackQueryHandler = _DummyTelegramObject
    telegram_ext.CommandHandler = _DummyTelegramObject
    telegram_ext.ContextTypes = SimpleNamespace(DEFAULT_TYPE=object)
    telegram_ext.Job = _DummyTelegramObject
    telegram_ext.JobQueue = _DummyTelegramObject
    telegram_ext.MessageHandler = _DummyTelegramObject
    telegram_ext.filters = SimpleNamespace(
        TEXT=_DummyFilter(),
        COMMAND=_DummyFilter(),
        VOICE=_DummyFilter(),
    )

    telegram_constants = types.ModuleType("telegram.constants")
    telegram_constants.ChatAction = SimpleNamespace(
        TYPING="typing", UPLOAD_PHOTO="upload_photo", UPLOAD_DOCUMENT="upload_document"
    )
    telegram_constants.ParseMode = SimpleNamespace(MARKDOWN_V2="MarkdownV2")

    telegram_error = types.ModuleType("telegram.error")
    telegram_error.BadRequest = _TelegramError
    telegram_error.Forbidden = _ForbiddenError
    telegram_error.NetworkError = _TelegramError
    telegram_error.RetryAfter = _TelegramError
    telegram_error.TimedOut = _TelegramError
    telegram_error.TelegramError = _TelegramError
    telegram.error = telegram_error

    modules = {
        "telegram": telegram,
        "telegram.constants": telegram_constants,
        "telegram.error": telegram_error,
        "telegram.ext": telegram_ext,
        "telegram.helpers": telegram_helpers,
    }
    with patch.dict(sys.modules, modules):
        sys.modules.pop("bot", None)
        return importlib.import_module("bot")


bot = _load_bot_with_telegram_stub()


class _Translator:
    supported_languages = ("en", "ru")

    def get_string(self, key: str, lang: str, **kwargs: object) -> str:
        return f"{key}:{lang}"


class _Message:
    def __init__(self, voice: object | None = None) -> None:
        self.voice = voice
        self.replies: list[str] = []

    async def reply_text(self, text: str, **kwargs: object) -> None:
        self.replies.append(text)


class _CallbackQuery:
    def __init__(self, data: str) -> None:
        self.data = data
        self.edits: list[tuple[str, object | None]] = []
        self.answered = False

    async def answer(self) -> None:
        self.answered = True

    async def edit_message_text(self, *, text: str, reply_markup: object | None = None) -> None:
        self.edits.append((text, reply_markup))


class _VoiceFile:
    async def download_to_drive(self, path: str) -> None:
        return None


class _Voice:
    async def get_file(self) -> _VoiceFile:
        return _VoiceFile()


class _Bot:
    def __init__(self, *, delete_fails: bool = False) -> None:
        self.delete_fails = delete_fails
        self.sent: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.deleted: list[tuple[object, ...]] = []
        self.drafts: list[dict[str, object]] = []

    async def send_message(self, *args: object, **kwargs: object) -> object:
        self.sent.append((args, kwargs))
        return SimpleNamespace(message_id=42)

    async def delete_message(self, *args: object, **kwargs: object) -> None:
        self.deleted.append(args)
        if self.delete_fails:
            raise RuntimeError("status cleanup failed")

    async def send_message_draft(self, **kwargs: object) -> bool:
        self.drafts.append(kwargs)
        return True

    async def send_chat_action(self, *args: object, **kwargs: object) -> None:
        return None


class _StreamingProvider:
    def __init__(self) -> None:
        self.chat_called = False

    async def chat(self, request: object) -> ChatResult:
        self.chat_called = True
        raise AssertionError("Streaming providers must not run a duplicate generation")

    async def stream_chat(self, request: object):
        yield ChatStreamEvent(delta="Fast ")
        await asyncio.sleep(0)
        yield ChatStreamEvent(delta="answer.")
        yield ChatStreamEvent(
            result=ChatResult(
                text="Fast answer.",
                model=ProviderModel(provider="fake", name="model", is_local=True),
                latency_ms=420,
            )
        )


class _NonStreamingProvider:
    async def chat(self, request: object) -> ChatResult:
        return ChatResult(
            text="Fallback answer.",
            model=ProviderModel(provider="fake", name="model", is_local=True),
            latency_ms=500,
        )


class _FailingTranscriber:
    async def transcribe(self, path: str, *, language: str) -> str:
        raise RuntimeError("transcription failed")


class _SuccessfulTranscriber:
    async def transcribe(self, path: str, *, language: str) -> str:
        return "voice text"


class _StateMutatingTranscriber:
    def __init__(self, chat_data: dict[str, object]) -> None:
        self.chat_data = chat_data

    async def transcribe(self, path: str, *, language: str) -> str:
        self.chat_data.update(language="en", web_enabled=True)
        return "voice text"


class _JobQueue:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def run_once(self, callback, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(schedule_removal=lambda: None)


class BotLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def test_legacy_modes_are_not_runtime_handlers(self) -> None:
        removed_handlers = {
            "deep_research_handler",
            "deep_search_handler",
            "deepseek_r1_handler",
            "fast_web_handler",
        }

        self.assertFalse([name for name in removed_handlers if hasattr(bot, name)])

    async def test_settings_hydrate_from_durable_repo_once(self) -> None:
        class Repo:
            def __init__(self) -> None:
                self.calls = 0

            async def get(self, chat_id: int) -> object:
                self.calls += 1
                return SimpleNamespace(
                    language="ru",
                    web_enabled=True,
                    persona="assistant",
                    memory_budget=1000,
                )

        repo = Repo()
        context = SimpleNamespace(
            chat_data={},
            application=SimpleNamespace(bot_data={"settings_repo": repo}),
        )

        await bot._ensure_settings_loaded(context, 42)
        await bot._ensure_settings_loaded(context, 42)

        self.assertEqual(
            context.chat_data,
            {
                "language": "ru",
                "web_enabled": True,
                "persona": "assistant",
                "memory_budget": 1000,
            },
        )
        self.assertEqual(repo.calls, 1)

    async def test_settings_reopens_route_and_language_controls(self) -> None:
        telegram_bot = _Bot()
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42))
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "ru", "web_enabled": True},
            application=SimpleNamespace(
                bot_data={"translator": _Translator()},
            ),
        )

        await bot.settings(update, context)

        self.assertEqual(len(telegram_bot.sent), 1)
        self.assertEqual(telegram_bot.sent[0][1]["text"], "settings_title:ru")
        self.assertIsNotNone(telegram_bot.sent[0][1]["reply_markup"])

    async def test_progress_draft_uses_nonzero_id_and_empty_thinking_text(self) -> None:
        telegram_bot = _Bot()

        sent = await bot._send_progress_draft(telegram_bot, 42)

        self.assertTrue(sent)
        self.assertEqual(telegram_bot.drafts[0]["chat_id"], 42)
        self.assertGreater(telegram_bot.drafts[0]["draft_id"], 0)
        self.assertEqual(telegram_bot.drafts[0]["text"], "")

    async def test_progress_draft_is_optional_for_old_wrappers(self) -> None:
        self.assertFalse(await bot._send_progress_draft(object(), 42))

    async def test_draft_publisher_keeps_latest_preview_and_reuses_id(self) -> None:
        telegram_bot = _Bot()
        updates: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        bot._queue_latest_draft(updates, "old")
        bot._queue_latest_draft(updates, "new")
        task = asyncio.create_task(bot._publish_draft_updates(telegram_bot, 42, 77, updates))

        for _ in range(10):
            if len(telegram_bot.drafts) >= 2:
                break
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        self.assertEqual([draft["draft_id"] for draft in telegram_bot.drafts], [77, 77])
        self.assertEqual(telegram_bot.drafts[-1]["text"], "new")

    async def test_fast_reply_streams_when_supported_and_sends_final_answer(self) -> None:
        telegram_bot = _Bot()
        provider = _StreamingProvider()
        message = _Message()
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42), message=message)
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "en"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                }
            ),
        )
        final_messages: list[tuple[str, object]] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final_messages.append((text, kwargs.get("parse_mode")))

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "question")

        self.assertFalse(provider.chat_called)
        self.assertEqual(len(final_messages), 1)
        self.assertIn("Fast answer", final_messages[0][0])
        self.assertIn("⚡ 0.4s", final_messages[0][0])

    async def test_fast_reply_falls_back_for_non_streaming_provider(self) -> None:
        telegram_bot = _Bot()
        message = _Message()
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42), message=message)
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "en"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": _NonStreamingProvider(),
                }
            ),
        )
        final_messages: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final_messages.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "question")

        self.assertEqual(len(final_messages), 1)
        self.assertIn("Fallback answer", final_messages[0])

    async def test_a_plain_answer_cut_at_the_cap_says_so(self) -> None:
        sent: list[str] = []

        class _CutProvider:
            def __init__(self, finish: str) -> None:
                self.finish = finish
                self.requests: list[object] = []

            async def chat(self, request: object) -> ChatResult:
                self.requests.append(request)
                return ChatResult(
                    text="Paragraph one. Paragraph tw",
                    model=ProviderModel(provider="fake", name="model", is_local=True),
                    latency_ms=500,
                    finish_reason=self.finish,
                )

        async def capture(update_arg, text: str, **kwargs: object) -> None:
            sent.append(text)

        for finish, expected in (("length", True), ("stop", False)):
            sent.clear()
            provider = _CutProvider(finish)
            context = SimpleNamespace(
                bot=_Bot(),
                chat_data={"language": "ru"},
                application=SimpleNamespace(
                    bot_data={
                        "translator": _Translator(),
                        "llm_semaphore": asyncio.Semaphore(1),
                        "inference_provider": provider,
                    }
                ),
            )
            update = SimpleNamespace(effective_chat=SimpleNamespace(id=43), message=_Message())
            with patch.object(bot, "send_rich", capture):
                await bot.fast_reply_handler(update, context, "translate")
            bot.clear(43)
            with self.subTest(finish=finish):
                self.assertEqual("answer_truncated:ru" in sent[0], expected)
                self.assertEqual(provider.requests[0].max_output_tokens, 4096)

    async def test_fast_reply_requests_visible_link_preview(self) -> None:
        # Fast Reply renders the model's markdown (including clickable links) and
        # asks Telegram for a visible link preview of the first URL.
        telegram_bot = _Bot()
        message = _Message()
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42), message=message)
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "en"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": _NonStreamingProvider(),
                }
            ),
        )
        final_messages: list[tuple[str, object]] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final_messages.append((text, kwargs.get("link_preview_options")))

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "question")

        self.assertEqual(len(final_messages), 1)
        self.assertIn("Fallback answer", final_messages[0][0])
        self.assertIsNotNone(final_messages[0][1])
        self.assertTrue(final_messages[0][1].prefer_large_media)
        self.assertTrue(final_messages[0][1].show_above_text)

    async def test_cancelling_idle_worker_does_not_over_acknowledge_queue(self) -> None:
        queue: StablePriorityQueue[object] = StablePriorityQueue(maxsize=1)
        task = asyncio.create_task(
            bot.worker(
                "test",
                queue,
                {"translator": _Translator(), "chat_locks": {}},
            )
        )
        await asyncio.sleep(0)

        task.cancel()
        result = (await asyncio.gather(task, return_exceptions=True))[0]

        self.assertIsInstance(result, asyncio.CancelledError)
        await queue.put(1, "still-usable")
        self.assertEqual(await queue.get(), (1, "still-usable"))
        queue.task_done()
        await queue.join()

    async def test_worker_passes_snapshotted_language_to_handler(self) -> None:
        queue = StablePriorityQueue(maxsize=1)
        called = asyncio.Event()
        captured: list[str | None] = []
        message = _Message()
        application = SimpleNamespace(bot_data={"llm_semaphore": asyncio.Semaphore(1)})
        context = SimpleNamespace(
            application=application,
            bot=object(),
            chat_data={"language": "en"},
        )
        update = SimpleNamespace(message=message)
        request = bot.Request(update, context, 7, "question", "ru", RouteIntent.LOCAL)
        await queue.put(1, request)

        async def fake_handler(
            update, context, query, *, language=None, images=(), documents=()
        ) -> None:
            captured.append(language)
            called.set()

        async def fake_typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        with (
            patch.object(bot, "fast_reply_handler", fake_handler),
            patch.object(bot, "send_typing_periodically", fake_typing),
        ):
            task = asyncio.create_task(
                bot.worker(
                    "test",
                    queue,
                    {"translator": _Translator(), "chat_locks": {}},
                )
            )
            await asyncio.wait_for(called.wait(), timeout=1)
            await asyncio.wait_for(queue.join(), timeout=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(captured, ["ru"])

    async def test_worker_fails_closed_for_web_snapshot_without_calling_local_model(self) -> None:
        queue = StablePriorityQueue(maxsize=1)
        message = _Message()
        application = SimpleNamespace(bot_data={"llm_semaphore": asyncio.Semaphore(1)})
        context = SimpleNamespace(
            application=application,
            bot=object(),
            chat_data={"language": "en", "web_enabled": False},
        )
        update = SimpleNamespace(message=message)
        await queue.put(1, bot.Request(update, context, 7, "latest news", "en", RouteIntent.WEB))

        async def forbidden_local_handler(*args: object, **kwargs: object) -> None:
            raise AssertionError("Web requests must not silently use local inference")

        async def fake_typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        with (
            patch.object(bot, "fast_reply_handler", forbidden_local_handler),
            patch.object(bot, "send_typing_periodically", fake_typing),
        ):
            task = asyncio.create_task(
                bot.worker(
                    "test",
                    queue,
                    {"translator": _Translator(), "chat_locks": {}},
                )
            )
            await asyncio.wait_for(queue.join(), timeout=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(message.replies, ["web_unavailable:en"])

    async def test_buffer_takes_route_and_language_from_newest_message(self) -> None:
        chat_id = 21
        queue = StablePriorityQueue(maxsize=1)
        message = _Message()
        update = SimpleNamespace(message=message)
        context = SimpleNamespace(
            job=SimpleNamespace(chat_id=chat_id),
            chat_data={"language": "ru", "web_enabled": False},
            application=SimpleNamespace(
                bot_data={"request_queue": queue, "translator": _Translator()}
            ),
        )
        bot.user_message_buffers[chat_id] = ["first"]
        bot.user_last_update[chat_id] = update
        bot._capture_request_snapshot(context, chat_id)
        # Web switched on between the two messages of one batch.
        context.chat_data.update(language="en", web_enabled=True)
        bot.user_message_buffers[chat_id].append("second")
        bot._capture_request_snapshot(context, chat_id)
        context.chat_data.update(language="de", web_enabled=False)

        try:
            await bot.process_buffered_messages(context)
            _, request = await queue.get()

            self.assertEqual(request.language, "en")
            self.assertIs(request.route_intent, RouteIntent.WEB)
        finally:
            queue.task_done()
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)
            bot.user_request_snapshots.pop(chat_id, None)

    async def test_new_chat_drops_the_pending_batch(self) -> None:
        # /new must not let the debounce job answer what was typed before it.
        chat_id = 22
        job = SimpleNamespace(removed=False)
        job.schedule_removal = lambda: setattr(job, "removed", True)
        message = _Message()
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        context = SimpleNamespace(
            chat_data={"language": "ru"},
            application=SimpleNamespace(bot_data={"translator": _Translator()}),
        )
        bot.user_message_buffers[chat_id] = ["old question"]
        bot.user_last_update[chat_id] = update
        bot.user_request_snapshots[chat_id] = ("ru", RouteIntent.WEB)
        bot.user_job_trackers[chat_id] = job

        await bot.new_chat(update, context)

        for registry in (
            bot.user_message_buffers,
            bot.user_last_update,
            bot.user_request_snapshots,
            bot.user_job_trackers,
        ):
            self.assertNotIn(chat_id, registry)
        self.assertTrue(job.removed)
        self.assertEqual(message.replies, ["new_chat_confirm:ru"])

    async def test_web_toggle_updates_chat_state_without_running_search(self) -> None:
        callback = _CallbackQuery(bot.ACTION_TOGGLE_WEB)
        context = SimpleNamespace(
            chat_data={"language": "en", "web_enabled": False},
            application=SimpleNamespace(bot_data={"translator": _Translator()}),
        )

        await bot.button(SimpleNamespace(callback_query=callback), context)

        self.assertTrue(callback.answered)
        self.assertTrue(context.chat_data["web_enabled"])
        self.assertEqual(callback.edits[0][0], "settings_title:en")

    async def test_voice_failure_replies_and_cleans_status(self) -> None:
        chat_id = 11
        telegram_bot = _Bot()
        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _FailingTranscriber(),
                }
            ),
        )

        await bot.handle_voice_message(update, context)

        self.assertEqual(message.replies, ["error_generic:ru"])
        self.assertEqual(telegram_bot.deleted, [(chat_id, 42)])

    async def test_voice_status_cleanup_failure_does_not_hide_transcript(self) -> None:
        chat_id = 12
        telegram_bot = _Bot(delete_fails=True)
        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        job_queue = _JobQueue()
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "en"},
            job_queue=job_queue,
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _SuccessfulTranscriber(),
                }
            ),
        )
        bot.user_message_buffers.pop(chat_id, None)
        bot.user_last_update.pop(chat_id, None)
        bot.user_job_trackers.pop(chat_id, None)
        bot.user_request_snapshots.pop(chat_id, None)

        try:
            await bot.handle_voice_message(update, context)

            self.assertEqual(telegram_bot.sent[1][0], (chat_id, "voice text"))
            # The user sees the raw transcript; the model gets it marked as a voice.
            self.assertEqual(bot.user_message_buffers[chat_id], [bot._voice_turn("voice text")])
            self.assertTrue(bot.user_message_buffers[chat_id][0].endswith("\nvoice text"))
            self.assertEqual(len(job_queue.calls), 1)
        finally:
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)
            bot.user_request_snapshots.pop(chat_id, None)

    async def test_a_text_sent_with_a_voice_waits_for_the_transcript(self) -> None:
        # Live: "send this voice as text" arrived before the voice was transcribed,
        # was answered alone, and the model said it cannot hear voice messages.
        chat_id = 14
        job_queue = _JobQueue()
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            job_queue=job_queue,
            job=SimpleNamespace(chat_id=chat_id),
            application=SimpleNamespace(bot_data={"translator": _Translator()}),
        )
        bot.user_message_buffers[chat_id] = ["пришли текстом"]
        bot.user_last_update[chat_id] = SimpleNamespace()
        bot._voice_in_progress[chat_id] = 1
        try:
            await bot.process_buffered_messages(context)

            self.assertEqual(bot.user_message_buffers[chat_id], ["пришли текстом"])
            self.assertIn(chat_id, bot.user_last_update)
        finally:
            bot._voice_in_progress.pop(chat_id, None)
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)

    async def test_the_voice_and_the_waiting_text_go_out_as_one_turn(self) -> None:
        chat_id = 15
        job_queue = _JobQueue()
        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            job_queue=job_queue,
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _SuccessfulTranscriber(),
                }
            ),
        )
        bot.user_message_buffers[chat_id] = ["пришли текстом"]
        try:
            await bot.handle_voice_message(update, context)

            self.assertEqual(
                bot.user_message_buffers[chat_id],
                ["пришли текстом", bot._voice_turn("voice text")],
            )
            self.assertEqual(len(job_queue.calls), 1)
            self.assertNotIn(chat_id, bot._voice_in_progress)
        finally:
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)
            bot.user_request_snapshots.pop(chat_id, None)

    async def test_the_voice_is_marked_before_the_hourglass_is_sent(self) -> None:
        # Sending the hourglass is an await: a text arriving during it must
        # already see the voice, or it is answered alone.
        chat_id = 17
        seen: list[object] = []

        class _WatchingBot(_Bot):
            async def send_message(self, *args: object, **kwargs: object) -> object:
                seen.append(bot._voice_in_progress.get(chat_id))
                return await super().send_message(*args, **kwargs)

        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        context = SimpleNamespace(
            bot=_WatchingBot(),
            chat_data={"language": "ru"},
            job_queue=_JobQueue(),
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _SuccessfulTranscriber(),
                }
            ),
        )
        try:
            await bot.handle_voice_message(update, context)

            self.assertEqual(seen[0], 1)
            self.assertNotIn(chat_id, bot._voice_in_progress)
        finally:
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)
            bot.user_request_snapshots.pop(chat_id, None)

    async def test_a_failed_voice_still_answers_the_text_that_waited(self) -> None:
        chat_id = 16
        job_queue = _JobQueue()
        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            job_queue=job_queue,
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _FailingTranscriber(),
                }
            ),
        )
        bot.user_message_buffers[chat_id] = ["пришли текстом"]
        try:
            await bot.handle_voice_message(update, context)

            self.assertEqual(message.replies, ["error_generic:ru"])
            self.assertEqual(len(job_queue.calls), 1)
            self.assertNotIn(chat_id, bot._voice_in_progress)
        finally:
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)

    def test_the_voice_note_asks_for_a_light_cleanup_and_nothing_invented(self) -> None:
        note = bot._voice_turn("")
        self.assertIn("transcribed automatically", note)
        self.assertIn("fix punctuation", note)
        self.assertIn("do not summarise, add or drop anything", note)

    async def test_voice_keeps_route_and_language_from_before_transcription(self) -> None:
        chat_id = 13
        telegram_bot = _Bot()
        message = _Message(_Voice())
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=chat_id), message=message)
        job_queue = _JobQueue()
        chat_data: dict[str, object] = {"language": "ru", "web_enabled": False}
        context = SimpleNamespace(
            bot=telegram_bot,
            chat_data=chat_data,
            job_queue=job_queue,
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "whisper_transcriber": _StateMutatingTranscriber(chat_data),
                }
            ),
        )

        try:
            await bot.handle_voice_message(update, context)

            self.assertEqual(
                bot.user_request_snapshots[chat_id],
                ("ru", RouteIntent.LOCAL),
            )
            self.assertEqual(chat_data, {"language": "en", "web_enabled": True})
        finally:
            bot.user_message_buffers.pop(chat_id, None)
            bot.user_last_update.pop(chat_id, None)
            bot.user_job_trackers.pop(chat_id, None)
            bot.user_request_snapshots.pop(chat_id, None)


class _FakeAgent:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, object]] = []

    async def run(self, query: str, language: str, **kwargs: object):
        self.calls.append({"query": query, "language": language, **kwargs})
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        on_progress = kwargs.get("on_progress")
        if on_progress is not None:
            on_progress("search")
        return self.outcome


def _agent_answer(
    text: str, *, sources=(), searches: int = 0, search_errors: int = 0, truncated: bool = False
):
    from brainy_core.web_agent import AgentAnswer

    return AgentAnswer(
        text=text,
        model=ProviderModel(provider="omnirouter", name="openai/gpt-oss-120b", is_local=False),
        sources=tuple(sources),
        searches=searches,
        pages_read=0,
        steps=2 if searches else 1,
        search_errors=search_errors,
        truncated=truncated,
    )


class AgenticWebReplyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Use the bot module's own memory functions: it was imported under a
        # patched sys.modules, so a fresh brainy_core.memory import is another instance.
        bot.clear(4242)
        self.addCleanup(bot.clear, 4242)
        self.message = _Message()
        self.update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=4242),
            effective_message=self.message,
            message=self.message,
        )
        self.sent: list[tuple[str, dict[str, object]]] = []

    def _context(self, agent: object | None, **bot_data: object):
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "en", "memory_budget": 1000},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "web_agent": agent,
                    **bot_data,
                }
            ),
        )

    async def _run(self, context, query: str = "latest rust?") -> None:
        async def capture(update_arg, text: str, **kwargs: object) -> None:
            self.sent.append((text, kwargs))

        with patch.object(bot, "send_rich", capture):
            await bot.agentic_web_reply_handler(self.update, context, query, language="en")

    async def test_web_answer_gets_app_sources_and_drops_model_links(self) -> None:
        from brainy_core.web_agent import WebSource

        agent = _FakeAgent(
            _agent_answer(
                "Rust 1.99, see [here](https://evil.example/x) or https://evil.example/y",
                sources=(
                    WebSource("https://blog.example.org/rust-199", "Rust 1.99", True),
                    WebSource("https://www.example.com/releases", "Releases"),
                    WebSource("https://c.example/3", "C"),
                    WebSource("https://d.example/4", "D"),
                ),
                searches=1,
            )
        )
        context = self._context(agent)

        await self._run(context)

        self.assertEqual(len(self.sent), 1)
        text, kwargs = self.sent[0]
        self.assertNotIn("](https://evil.example", text)
        self.assertIn("`https://evil.example/y`", text)
        self.assertIn("1. [Blog.example.org](https://blog.example.org/rust-199)", text)
        self.assertIn("2. [Example.com](https://www.example.com/releases)", text)
        self.assertIn("3. [C.example](https://c.example/3)", text)
        self.assertNotIn("d.example", text)
        self.assertIn("🌐 ", text)
        self.assertIn("gpt-oss-120b", text)
        # Pages are read on every search now: no "explore sources" button.
        self.assertNotIn("reply_markup", kwargs)
        self.assertEqual(self.message.replies, [])
        self.assertEqual(agent.calls[0]["llm_gate"], context.application.bot_data["llm_semaphore"])
        history = bot.get_history(4242, 1000)
        self.assertEqual([m.role for m in history], ["user", "assistant"])
        self.assertEqual(history[0].content, "latest rust?")

    async def test_memory_keeps_the_text_of_a_sent_file(self) -> None:
        # Live: memory held only "📄 name"; "improve it" got "I can't see the design".
        from brainy_core.file_export import export_file

        page = "<!DOCTYPE html><html><body><h1>Coffee</h1></body></html>"
        payload = export_file("coffee.html", page)
        agent = _FakeAgent(dataclasses.replace(_agent_answer(""), files=(payload,)))
        context = self._context(agent)

        with patch.object(bot, "_current_memory_budget", lambda _context: 10_000):
            await self._run(context, "make a coffee page")

        history = bot.get_history(4242, 10_000)
        self.assertIn("📄 coffee.html", history[-1].content)
        self.assertIn("[file sent: coffee.html]", history[-1].content)
        self.assertIn("<h1>Coffee</h1>", history[-1].content)

    def test_a_long_file_is_cut_to_half_the_memory_budget(self) -> None:
        from brainy_core.file_export import export_file

        payload = export_file("big.py", "x = 1\n" * 4000)
        with patch.object(bot, "_current_memory_budget", lambda _context: 10_000):
            kept = bot._assistant_turn(None, "Done.", (payload,))
            self.assertEqual(bot._assistant_turn(None, "Done.", ()), "Done.")
        self.assertTrue(kept.startswith("Done."))
        self.assertIn("[… file truncated in memory]", kept)
        self.assertLess(len(kept), 5_200)
        with patch.object(bot, "_current_memory_budget", lambda _context: 150_000):
            big = bot._assistant_turn(None, "Done.", (payload,))
        self.assertNotIn("[… file truncated in memory]", big)
        self.assertGreater(len(big), 24_000)
        with patch.object(bot, "_current_memory_budget", lambda _context: 0):
            self.assertEqual(bot._assistant_turn(None, "Done.", (payload,)), "Done.")

    async def test_a_web_answer_cut_at_the_cap_says_so(self) -> None:
        await self._run(self._context(_FakeAgent(_agent_answer("Half of", truncated=True))))
        self.assertIn("answer_truncated:en", self.sent[0][0])

        self.sent.clear()
        await self._run(self._context(_FakeAgent(_agent_answer("Whole answer."))))
        self.assertNotIn("answer_truncated", self.sent[0][0])

    async def test_a_file_asked_for_with_web_on_is_written_from_the_search(self) -> None:
        from brainy_core.web_agent import WebSource

        provider = _FileProvider(content="| Город | Люди |\n|---|---|\n| Москва | 13 010 112 |\n")

        class _SearchThenFileAgent:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            async def run(self, query, language, **kwargs):
                self.calls.append(kwargs)
                kwargs["on_tool_output"]("[1] Население Москвы 13 010 112 человек")
                tool = next(t for t in kwargs["extra_tools"] if t.spec.name == "send_file")
                from brainy_core.tool_agent import AgentArtifacts

                bag = AgentArtifacts()
                await tool.handler({"filename": "cities.xlsx", "brief": "таблица"}, bag, None)
                answer = _agent_answer(
                    "Готово.",
                    sources=(WebSource("https://stat.example/msk", "Росстат", True),),
                    searches=1,
                )
                return dataclasses.replace(answer, files=tuple(bag.files))

        agent = _SearchThenFileAgent()
        message = _ImageMessage()
        self.update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=4242),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            effective_message=message,
            message=message,
        )
        context = self._context(agent, inference_provider=provider, file_output_enabled=True)

        await self._run(context, "найди население Москвы и сделай xlsx")

        self.assertEqual(len(message.documents), 1)
        self.assertEqual(message.documents[0][1]["caption"].split(" ·")[0], "📄 cities.xlsx")
        writer_request = provider.requests[-1]
        self.assertIn("13 010 112", writer_request.messages[-1].content)
        self.assertTrue(any("send_file" in rule for rule in agent.calls[0]["extra_rules"]))
        text, _ = self.sent[0]
        self.assertIn("📄", text)

    async def test_free_mode_web_agent_gets_no_picture_or_file_tools(self) -> None:
        agent = _FakeAgent(_agent_answer("Hello!"))
        context = self._context(
            agent,
            inference_provider=_FileProvider(),
            access_store=object(),
            file_output_enabled=True,
        )
        context.chat_data["paid_until"] = 0.0

        await self._run(context)

        self.assertEqual(list(agent.calls[0]["extra_tools"]), [])

    async def test_direct_answer_has_no_sources_or_explore_button(self) -> None:
        agent = _FakeAgent(_agent_answer("Hello!"))

        await self._run(self._context(agent), "hi")

        text, kwargs = self.sent[0]
        self.assertTrue(text.startswith("Hello!"))
        self.assertIn("⚡ ", text)
        self.assertNotIn("](http", text)
        self.assertNotIn("reply_markup", kwargs)

    async def test_failed_web_is_reported_instead_of_an_unchecked_answer(self) -> None:
        agent = _FakeAgent(_agent_answer("Probably 1.80.", searches=1, search_errors=1))

        await self._run(self._context(agent))

        self.assertEqual(self.sent, [])
        self.assertEqual(self.message.replies, ["web_unavailable:en"])

    async def test_provider_failure_uses_the_fixed_pipeline(self) -> None:
        from brainy_core import ProviderUnavailableError

        agent = _FakeAgent(ProviderUnavailableError("omnirouter", 503))
        fallback_calls: list[tuple[str, str]] = []

        async def fake_grounded(update, context, query, *, language) -> None:
            fallback_calls.append((query, language))

        with patch.object(bot, "grounded_web_reply_handler", fake_grounded):
            await self._run(self._context(agent))

        self.assertEqual(fallback_calls, [("latest rust?", "en")])
        self.assertEqual(self.sent, [])
        self.assertEqual(self.message.replies, [])

    async def test_missing_agent_uses_the_fixed_pipeline(self) -> None:
        fallback_calls: list[str] = []

        async def fake_grounded(update, context, query, *, language) -> None:
            fallback_calls.append(query)

        with patch.object(bot, "grounded_web_reply_handler", fake_grounded):
            await self._run(self._context(None))

        self.assertEqual(fallback_calls, ["latest rust?"])

    async def test_deadline_and_unexpected_errors_reply_once(self) -> None:
        class SlowAgent:
            async def run(self, *args: object, **kwargs: object):
                await asyncio.sleep(5)

        with patch.object(bot, "_AGENT_DEADLINE_SECONDS", 0.01):
            await self._run(self._context(SlowAgent()))
        self.assertEqual(self.message.replies, ["error_timeout:en"])

        self.message.replies.clear()
        await self._run(self._context(_FakeAgent(RuntimeError("boom"))))
        self.assertEqual(self.message.replies, ["web_unavailable:en"])
        self.assertEqual(self.sent, [])

    async def test_a_file_request_gets_the_writer_time_on_top_of_the_search_budget(self) -> None:
        # A long file streams for minutes; the search budget alone would cut it.
        class SlowFileAgent:
            async def run(self, *args: object, **kwargs: object):
                await asyncio.sleep(0.15)
                return _agent_answer("Готово")

        with (
            patch.object(bot, "_AGENT_DEADLINE_SECONDS", 0.05),
            patch.object(bot, "_AGENT_FILE_EXTRA_SECONDS", 1.0),
        ):
            context = self._context(
                SlowFileAgent(), inference_provider=_FileProvider(), file_output_enabled=True
            )
            self.update.effective_user = SimpleNamespace(id=7, is_bot=False)
            await self._run(context)
            self.assertEqual(self.message.replies, [])
            self.assertTrue(self.sent[0][0].startswith("Готово"))

            self.sent.clear()
            await self._run(self._context(SlowFileAgent()))
            self.assertEqual(self.message.replies, ["error_timeout:en"])

    async def test_worker_sends_web_requests_to_the_agentic_handler(self) -> None:
        queue = StablePriorityQueue(maxsize=1)
        called = asyncio.Event()
        seen: list[tuple[str, str]] = []
        context = self._context(None)
        await queue.put(1, bot.Request(self.update, context, 4242, "news?", "ru", RouteIntent.WEB))

        async def fake_agentic(update, context, query, *, language) -> None:
            seen.append((query, language))
            called.set()

        async def fake_typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        with (
            patch.object(bot, "agentic_web_reply_handler", fake_agentic),
            patch.object(bot, "send_typing_periodically", fake_typing),
        ):
            task = asyncio.create_task(
                bot.worker("test", queue, {"translator": _Translator(), "chat_locks": {}})
            )
            await asyncio.wait_for(called.wait(), timeout=1)
            await asyncio.wait_for(queue.join(), timeout=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(seen, [("news?", "ru")])


class _RecordedHandler:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


class HandlerRegistrationTests(unittest.TestCase):
    def _registered(self, **bot_data: object) -> list[_RecordedHandler]:
        added: list[_RecordedHandler] = []
        self.error_handlers: list[object] = []
        application = SimpleNamespace(
            add_handler=added.append,
            add_error_handler=self.error_handlers.append,
            bot_data=bot_data,
        )
        any_filter = _DummyFilter()
        fake_filters = SimpleNamespace(
            TEXT=any_filter,
            COMMAND=any_filter,
            VOICE=any_filter,
            PHOTO=any_filter,
            Document=SimpleNamespace(ALL=any_filter),
        )
        with (
            patch.object(bot, "filters", fake_filters),
            patch.object(bot, "MessageHandler", _RecordedHandler),
            patch.object(bot, "CommandHandler", _RecordedHandler),
            patch.object(bot, "CallbackQueryHandler", _RecordedHandler),
        ):
            bot._register_handlers(application)
        return added

    def test_unhandled_errors_go_to_the_logging_handler(self) -> None:
        self._registered()
        self.assertEqual(self.error_handlers, [bot._log_unhandled_error])

    def test_document_uploads_do_not_block_other_updates(self) -> None:
        added = self._registered()

        by_callback = {handler.args[-1]: handler for handler in added}
        self.assertIs(by_callback[bot.handle_document_message].kwargs.get("block"), False)
        self.assertNotIn("block", by_callback[bot.handle_message].kwargs)
        self.assertEqual(len(added), 8)

    def test_image_command_exists_only_when_a_generator_is_configured(self) -> None:
        without = {handler.args[-1] for handler in self._registered(image_generator=None)}
        added = self._registered(image_generator=object())

        by_callback = {handler.args[-1]: handler for handler in added}
        self.assertNotIn(bot.image_command, without)
        self.assertEqual(by_callback[bot.image_command].args[0], "image")
        self.assertIs(by_callback[bot.image_command].kwargs.get("block"), False)
        self.assertEqual(len(added), 9)

    def test_tasks_command_exists_only_when_reminders_are_on(self) -> None:
        without = {handler.args[-1] for handler in self._registered(tasks_store=None)}
        added = {handler.args[-1]: handler for handler in self._registered(tasks_store=object())}

        self.assertNotIn(bot.tasks_command, without)
        self.assertEqual(added[bot.tasks_command].args[0], "tasks")

    def test_feedback_command_exists_only_when_owner_chats_are_set(self) -> None:
        without = {handler.args[-1] for handler in self._registered(feedback_chat_ids=())}
        added = {handler.args[-1]: handler for handler in self._registered(feedback_chat_ids=(1,))}

        self.assertNotIn(bot.feedback_command, without)
        self.assertEqual(added[bot.feedback_command].args[0], "feedback")


class _ImageMessage(_Message):
    def __init__(self, *, photo_fails: bool = False, photo_forbidden: bool = False) -> None:
        super().__init__()
        self.photo_fails = photo_fails
        self.photo_forbidden = photo_forbidden
        self.photos: list[tuple[object, dict[str, object]]] = []
        self.documents: list[tuple[object, dict[str, object]]] = []

    async def reply_photo(self, photo: object, **kwargs: object) -> None:
        if hasattr(photo, "consume"):
            photo.consume()
        if self.photo_forbidden:
            raise _ForbiddenError("bot is not allowed to send photos here")
        if self.photo_fails:
            raise _TelegramError("PHOTO_INVALID_DIMENSIONS")
        self.photos.append((photo, kwargs))

    async def reply_document(self, document: object, **kwargs: object) -> None:
        if hasattr(document, "consume"):
            document.consume()
        self.documents.append((document, kwargs))


class _ImageGeneratorStub:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.prompts: list[str] = []

    async def generate(self, prompt: str) -> GeneratedImage:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return GeneratedImage(
            data=b"\xff\xd8\xff picture",
            mime_type="image/jpeg",
            extension="jpg",
            model="vendor/image-model",
            latency_ms=1500.0,
        )


class ImageCommandTests(unittest.IsolatedAsyncioTestCase):
    CHAT_ID = 7
    USER_ID = 42

    def _context(self, generator: object, *, limit: int = 1, args: tuple[str, ...] = ("a", "fox")):
        self.limiter = DailyAttemptLimiter(limit)
        self.budget = bot.ImageToolBudget(generator, self.limiter, asyncio.Semaphore(1))
        bot_data: dict[str, object] = {
            "translator": _Translator(),
            "image_generator": generator,
            "image_tool_budget": self.budget,
        }
        return SimpleNamespace(
            bot=_Bot(),
            args=list(args),
            chat_data={"language": "en"},
            application=SimpleNamespace(bot_data=bot_data),
        )

    async def _send(
        self,
        context,
        message: _ImageMessage | None,
        *,
        chat_id: int = CHAT_ID,
        user_id: int = USER_ID,
        sender_is_bot: bool = False,
    ) -> None:
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=chat_id),
            effective_user=SimpleNamespace(id=user_id, is_bot=sender_is_bot),
            effective_message=message,
            message=message,
        )
        await bot.image_command(update, context)

    async def test_picture_is_sent_as_a_photo(self) -> None:
        generator = _ImageGeneratorStub()
        message = _ImageMessage()

        await self._send(self._context(generator, args=("a", "red", "fox")), message)

        self.assertEqual(generator.prompts, ["a red fox"])
        self.assertEqual(message.replies, [])
        self.assertEqual(message.documents, [])
        ((picture, kwargs),) = message.photos
        self.assertEqual(picture.filename, "image.jpg")
        self.assertEqual(kwargs, {"caption": "🎨 1.5s · image-model"})

    async def test_missing_description_shows_usage_and_costs_nothing(self) -> None:
        generator = _ImageGeneratorStub()
        message = _ImageMessage()

        await self._send(self._context(generator, args=()), message)

        self.assertEqual(message.replies, ["image_usage:en"])
        self.assertEqual(generator.prompts, [])
        self.assertTrue(self.limiter.reserve(self.USER_ID))

    async def test_daily_allowance_stops_further_requests(self) -> None:
        generator = _ImageGeneratorStub()
        context = self._context(generator, limit=1)
        first, second = _ImageMessage(), _ImageMessage()

        await self._send(context, first)
        await self._send(context, second)

        self.assertEqual(len(first.photos), 1)
        self.assertEqual(second.replies, ["error_image_limit:en"])
        self.assertEqual(second.photos, [])
        self.assertEqual(len(generator.prompts), 1)

    async def test_allowance_follows_the_person_across_chats(self) -> None:
        generator = _ImageGeneratorStub()
        context = self._context(generator, limit=1)
        private, group = _ImageMessage(), _ImageMessage()

        await self._send(context, private)
        await self._send(context, group, chat_id=-100200)

        self.assertEqual(len(private.photos), 1)
        self.assertEqual(group.replies, ["error_image_limit:en"])
        self.assertEqual(len(generator.prompts), 1)

    async def test_group_members_have_separate_allowances(self) -> None:
        context = self._context(_ImageGeneratorStub(), limit=1)
        first, second = _ImageMessage(), _ImageMessage()

        await self._send(context, first, chat_id=-100200, user_id=11)
        await self._send(context, second, chat_id=-100200, user_id=12)

        self.assertEqual((len(first.photos), len(second.photos)), (1, 1))

    async def test_anonymous_senders_share_the_allowance_of_their_chat(self) -> None:
        context = self._context(_ImageGeneratorStub(), limit=1)
        first, second, elsewhere = _ImageMessage(), _ImageMessage(), _ImageMessage()
        anonymous = {"user_id": 1087968824, "sender_is_bot": True}

        await self._send(context, first, chat_id=-100200, **anonymous)
        await self._send(context, second, chat_id=-100200, **anonymous)
        await self._send(context, elsewhere, chat_id=-100300, **anonymous)

        self.assertEqual(len(first.photos), 1)
        self.assertEqual(second.replies, ["error_image_limit:en"])
        self.assertEqual(len(elsewhere.photos), 1)

    async def test_exhausted_shared_budget_returns_the_attempt(self) -> None:
        message = _ImageMessage()

        await self._send(self._context(_ImageGeneratorStub(ImageError("limit"))), message)

        self.assertEqual(message.replies, ["error_image_limit:en"])
        self.assertTrue(self.limiter.reserve(self.USER_ID))

    async def test_failed_requests_are_explained_and_spend_the_attempt(self) -> None:
        cases: dict[str, Exception] = {
            "error_image_filtered:en": ImageError("filtered"),
            "error_image_unavailable:en": ImageError("unavailable", 502),
        }
        for reply, error in cases.items():
            with self.subTest(reply=reply):
                message = _ImageMessage()

                await self._send(self._context(_ImageGeneratorStub(error)), message)

                self.assertEqual(message.replies, [reply])
                self.assertEqual(message.photos, [])
                self.assertFalse(self.limiter.reserve(self.USER_ID))

    async def test_unexpected_failure_is_reported_to_the_user(self) -> None:
        message = _ImageMessage()

        await self._send(self._context(_ImageGeneratorStub(RuntimeError("boom"))), message)

        self.assertEqual(message.replies, ["error_image_unavailable:en"])

    async def test_photo_refused_by_telegram_is_sent_as_a_file(self) -> None:
        message = _ImageMessage(photo_fails=True)

        await self._send(self._context(_ImageGeneratorStub()), message)

        self.assertEqual(message.replies, [])
        ((document, kwargs),) = message.documents
        self.assertEqual(document.filename, "image.jpg")
        self.assertEqual(kwargs, {"caption": "🎨 1.5s · image-model", "do_quote": False})

    async def test_the_file_fallback_does_not_reuse_the_photo_object(self) -> None:
        # python-telegram-bot consumes the file it is handed; re-sending the same
        # InputFile raised AttributeError inside the library and the picture that
        # had already been paid for was lost.
        message = _ImageMessage(photo_fails=True)
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        image = GeneratedImage(
            data=b"\xff\xd8\xff picture",
            mime_type="image/jpeg",
            extension="jpg",
            model="vendor/image-model",
            latency_ms=1500.0,
        )

        await bot._send_drawn_image(update, image, "en")

        self.assertEqual(message.photos, [])
        ((document, kwargs),) = message.documents
        self.assertEqual(document.filename, "image.jpg")
        self.assertFalse(kwargs.get("do_quote", True))

    async def test_a_permanent_photo_refusal_still_sends_the_file(self) -> None:
        # Forbidden is not a transport blip: retrying costs nothing, and the
        # picture that already spent quota must not be dropped because of it.
        message = _ImageMessage(photo_forbidden=True)

        await self._send(self._context(_ImageGeneratorStub()), message)

        ((document, kwargs),) = message.documents
        self.assertEqual(document.filename, "image.jpg")
        self.assertEqual(kwargs["do_quote"], False)
        self.assertEqual(message.replies, [])

    async def test_failed_status_indicator_does_not_lose_the_picture(self) -> None:
        class _SlowGenerator(_ImageGeneratorStub):
            async def generate(self, prompt: str) -> GeneratedImage:
                await asyncio.sleep(0.01)  # lets the status indicator run and fail
                return await super().generate(prompt)

        class _NoChatActionBot(_Bot):
            async def send_chat_action(self, *args: object, **kwargs: object) -> None:
                raise RuntimeError("chat action refused")

        context = self._context(_SlowGenerator())
        context.bot = _NoChatActionBot()
        message = _ImageMessage()

        await self._send(context, message)

        self.assertEqual(len(message.photos), 1)
        self.assertEqual(message.replies, [])

    async def test_requests_are_counted_only_while_they_run(self) -> None:
        context = self._context(None, limit=5)
        bot_data = context.application.bot_data
        seen: list[object] = []

        class _Observing(_ImageGeneratorStub):
            async def generate(self, prompt: str) -> GeneratedImage:
                seen.append(bot_data["image_tool_budget"].pending)
                return await super().generate(prompt)

        for generator in (_Observing(), _Observing(ImageError("unavailable", 502))):
            budget = bot.ImageToolBudget(generator, self.limiter, asyncio.Semaphore(1))
            bot_data["image_tool_budget"] = budget
            await self._send(context, _ImageMessage())

        self.assertEqual(seen, [1, 1])
        self.assertEqual(bot_data["image_tool_budget"].pending, 0)

    async def test_burst_beyond_the_queue_is_refused_without_waiting(self) -> None:
        release = asyncio.Event()

        class _Blocking(_ImageGeneratorStub):
            async def generate(self, prompt: str) -> GeneratedImage:
                await release.wait()
                return await super().generate(prompt)

        generator = _Blocking()
        context = self._context(generator, limit=5)
        messages = [_ImageMessage() for _ in range(3)]
        with patch.object(bot, "_IMAGE_MAX_PENDING", 2):
            tasks = [
                asyncio.create_task(self._send(context, message, user_id=20 + index))
                for index, message in enumerate(messages)
            ]
            await asyncio.sleep(0.01)
            replies_while_blocked = [list(message.replies) for message in messages]
            release.set()
            await asyncio.gather(*tasks)

        self.assertEqual(replies_while_blocked, [[], [], ["error_image_unavailable:en"]])
        self.assertEqual([len(message.photos) for message in messages], [1, 1, 0])
        self.assertEqual(len(generator.prompts), 2)
        # The refused request did not spend the person's attempt.
        self.assertEqual([self.limiter.reserve(22) for _ in range(6)], [True] * 5 + [False])

    async def test_edited_command_does_not_generate_again(self) -> None:
        generator = _ImageGeneratorStub()

        await self._send(self._context(generator), None)

        self.assertEqual(generator.prompts, [])
        self.assertTrue(self.limiter.reserve(self.USER_ID))


class _DrawProvider:
    """A tool-capable provider that asks for one picture, then answers."""

    supports_tools = True

    def __init__(self) -> None:
        self.requests: list[object] = []

    @property
    def model(self) -> ProviderModel:
        return ProviderModel(provider="fake", name="draw-model", is_local=False)

    async def chat(self, request: object) -> ChatResult:
        self.requests.append(request)
        last = request.messages[-1]
        asks_to_draw = last.role == "user" and "нарисуй" in last.content
        if asks_to_draw and last.role == "user" and len(self.requests) == 1:
            return ChatResult(
                text="",
                model=self.model,
                latency_ms=10,
                tool_calls=(
                    ToolCall(
                        id="call-1",
                        name="generate_image",
                        arguments='{"prompt": "a red fox"}',
                    ),
                ),
            )
        return ChatResult(text="Готово.", model=self.model, latency_ms=20)


class _ToolsDownProvider(_DrawProvider):
    """Tools are offered, the tool call breaks, the plain answer works."""

    async def chat(self, request: object) -> ChatResult:
        self.requests.append(request)
        if request.tools:
            from brainy_core.inference import ProviderUnavailableError

            raise ProviderUnavailableError("down")
        return ChatResult(text="Ответ.", model=self.model, latency_ms=20)

    async def stream_chat(self, request: object):
        yield SimpleNamespace(delta="", result=await self.chat(request))


class ToolsFailedPromptTests(unittest.IsolatedAsyncioTestCase):
    """A paid user whose tools broke is not told the bot cannot do it."""

    async def _answer(self, *, paid: bool) -> str:
        provider = _ToolsDownProvider()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=44),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        _ImageGeneratorStub(), DailyAttemptLimiter(5), asyncio.Semaphore(1)
                    ),
                }
            ),
        )
        with (
            patch.object(bot, "_has_full_access", lambda _context: paid),
            patch.object(bot, "send_rich", lambda *args, **kwargs: asyncio.sleep(0)),
        ):
            await bot.fast_reply_handler(update, context, "напомни через 5 минут")
        plain = [r for r in provider.requests if not r.tools]
        self.assertEqual(len(plain), 1)
        return plain[0].messages[0].content

    async def test_paid_user_hears_it_failed_not_that_it_is_impossible(self) -> None:
        system = await self._answer(paid=True)
        self.assertNotIn("cannot set reminders", system)
        self.assertIn("did not work for this reply", system)

    async def test_free_user_keeps_the_plain_prompt(self) -> None:
        system = await self._answer(paid=False)
        self.assertIn("cannot set reminders", system)
        self.assertNotIn("did not work", system)
        self.assertIn("You are in free mode", system)

    async def test_paid_user_is_not_told_it_is_free_mode(self) -> None:
        self.assertNotIn("free mode", await self._answer(paid=True))


class ImageToolReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_picture_the_model_draws_goes_to_the_chat_that_asked(self) -> None:
        provider = _DrawProvider()
        generator = _ImageGeneratorStub()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        generator, DailyAttemptLimiter(5), asyncio.Semaphore(1)
                    ),
                }
            ),
        )
        final: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "нарисуй лису")

        self.assertEqual(generator.prompts, ["a red fox"])
        ((picture, _),) = message.photos
        self.assertEqual(picture.filename, "image.jpg")
        self.assertEqual(len(final), 1)
        self.assertIn("Готово.", final[0])
        self.assertIn("🎨", final[0])

    async def test_a_picture_without_a_sentence_still_closes_the_turn(self) -> None:
        # Live: gemma4:e2b drew and then wrote nothing. The picture must arrive and
        # the turn must be recorded, not end with an open draft and no footer.
        provider = _DrawProvider()
        provider.chat = _silent_after_tool(provider.chat)  # type: ignore[assignment]
        generator = _ImageGeneratorStub()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=43),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        generator, DailyAttemptLimiter(5), asyncio.Semaphore(1)
                    ),
                }
            ),
        )
        final: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "нарисуй лису")

        self.assertEqual(len(message.photos), 1)
        self.assertEqual(len(final), 1)
        self.assertTrue(final[0].startswith("🎨"))

    async def test_without_a_budget_the_model_is_never_offered_the_tool(self) -> None:
        provider = _DrawProvider()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": None,
                }
            ),
        )

        with patch.object(bot, "send_rich", lambda *args, **kwargs: asyncio.sleep(0)):
            await bot.fast_reply_handler(update, context, "нарисуй лису")

        self.assertEqual(message.photos, [])
        self.assertEqual(provider.requests[0].tools, ())

    async def test_a_photo_is_answered_with_the_photo_in_view_and_the_tool_offered(self) -> None:
        """The attachment must not be dropped just because a tool is on the request."""

        provider = _DrawProvider()
        generator = _ImageGeneratorStub()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        generator, DailyAttemptLimiter(5), asyncio.Semaphore(1)
                    ),
                }
            ),
        )

        with patch.object(bot, "send_rich", lambda *args, **kwargs: asyncio.sleep(0)):
            await bot.fast_reply_handler(update, context, "что на фото?", images=("base64",))

        request = provider.requests[0]
        self.assertEqual(request.messages[-1].images, ("base64",))
        self.assertEqual([spec.name for spec in request.tools], [IMAGE_TOOL])
        self.assertEqual(message.photos, [])

    async def test_the_allowance_is_checked_before_the_tool_is_offered(self) -> None:
        """A model must not spend its output budget on a tool call it cannot make."""

        provider = _DrawProvider()
        generator = _ImageGeneratorStub()
        message = _ImageMessage()
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42),
            effective_user=SimpleNamespace(id=7, is_bot=False),
            message=message,
            effective_message=message,
        )
        limiter = DailyAttemptLimiter(1)
        self.assertTrue(limiter.reserve(7))
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        generator, limiter, asyncio.Semaphore(1)
                    ),
                }
            ),
        )

        with patch.object(bot, "send_rich", lambda *args, **kwargs: asyncio.sleep(0)):
            await bot.fast_reply_handler(update, context, "нарисуй лису")

        self.assertEqual(provider.requests[0].tools, ())
        self.assertEqual(generator.prompts, [])


class MemorySettingsTests(unittest.TestCase):
    def test_a_stored_legacy_budget_is_mapped_forward_not_reset(self) -> None:
        # A chat saved on 1000 before the ladder changed: reading it must not
        # silently mean "no memory".
        context = SimpleNamespace(
            application=SimpleNamespace(bot_data={}), chat_data={"memory_budget": 1000}
        )

        self.assertEqual(bot._current_memory_budget(context), 10_000)

    def test_an_unknown_budget_falls_back_to_the_default(self) -> None:
        context = SimpleNamespace(
            application=SimpleNamespace(bot_data={}), chat_data={"memory_budget": 777}
        )

        self.assertEqual(bot._current_memory_budget(context), bot.DEFAULT_MEMORY_BUDGET)

    def test_every_ladder_step_has_a_label_and_a_short_footer_name(self) -> None:
        # The settings screen and the footer read the same two maps: a step the
        # footer cannot name used to print "off" next to a chat that had memory.
        self.assertEqual(set(bot._MEMORY_SHORT), set(bot.MEMORY_BUDGET_OPTIONS))
        self.assertEqual(
            {budget: label for budget, label in bot._MEMORY_SHORT.items() if label},
            {10_000: "~10k", 50_000: "~50k", 150_000: "~150k"},
        )
        translator = _Translator()
        for budget in bot.MEMORY_BUDGET_OPTIONS:
            text = translator.get_string(
                bot.BUDGET_LABEL_KEY[budget],
                "en",
                value=(bot._MEMORY_SHORT[budget] or "").lstrip("~"),
            )
            self.assertTrue(text.strip(), budget)


def _silent_after_tool(chat):
    """Wrap a provider so the call that follows a tool result returns no text.

    That is the "the model drew it and said nothing" shape, which must still
    deliver the artefact.
    """

    async def wrapped(request: object) -> ChatResult:
        if any(message.role == "tool" for message in request.messages):
            return ChatResult(
                text="", model=ProviderModel("fake", "file-model", False), latency_ms=5
            )
        return await chat(request)

    return wrapped


class _FileProvider:
    """A tool-capable provider that sends one file, then answers."""

    supports_tools = True

    def __init__(self, content: str = "# Отчёт\n\nстрока один\n") -> None:
        self.content = content
        self.requests: list[object] = []

    @property
    def model(self) -> ProviderModel:
        return ProviderModel(provider="fake", name="file-model", is_local=False)

    async def chat(self, request: object) -> ChatResult:
        self.requests.append(request)
        if not request.tools:
            # The writer call: no tools at all, so this is the file's content.
            return ChatResult(text=self.content, model=self.model, latency_ms=5)
        messages = request.messages
        answered = any(message.role == "tool" for message in messages)
        last = messages[-1]
        if (
            not answered
            and last.role == "user"
            and ("файл" in last.content or "file" in last.content.lower())
        ):
            return ChatResult(
                text="",
                model=self.model,
                latency_ms=10,
                tool_calls=(
                    ToolCall(
                        id="call-file",
                        name="send_file",
                        arguments='{"filename": "report.md", "brief": "the quarterly report"}',
                    ),
                ),
            )
        return ChatResult(text="Готово, файл во вложении.", model=self.model, latency_ms=20)


class FileToolReplyTests(unittest.IsolatedAsyncioTestCase):
    def _context(self, provider, *, files: bool = True, images: bool = False) -> object:
        bot_data: dict[str, object] = {
            "translator": _Translator(),
            "llm_semaphore": asyncio.Semaphore(1),
            "inference_provider": provider,
            "image_tool_budget": (
                bot.ImageToolBudget(
                    _ImageGeneratorStub(), DailyAttemptLimiter(5), asyncio.Semaphore(1)
                )
                if images
                else None
            ),
        }
        if files:
            bot_data["file_output_enabled"] = True
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"},
            application=SimpleNamespace(bot_data=bot_data),
        )

    def _update(self, message, chat_id: int = 501, user_id: int = 77):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=chat_id),
            effective_user=SimpleNamespace(id=user_id, is_bot=False),
            message=message,
            effective_message=message,
        )

    async def _ask(self, context, update, query: str, *, documents=()) -> list[str]:
        final: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, query, documents=documents)
        return final

    async def asyncSetUp(self) -> None:
        bot.clear(getattr(self, "CHAT_ID", 501))

    async def test_a_file_the_model_writes_goes_to_the_chat_that_asked(self) -> None:
        provider = _FileProvider()
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)

        final = await self._ask(context, update, "сделай отчёт файлом")

        self.assertEqual(len(message.documents), 1)
        document, kwargs = message.documents[0]
        self.assertEqual(document.filename, "report.md")
        self.assertIn("report.md", kwargs["caption"])
        self.assertEqual(message.photos, [])
        self.assertIn("Готово", final[0])
        self.assertIn("📄", final[0])

    async def test_the_model_gets_the_file_content_it_wrote_from_the_writer(self) -> None:
        provider = _FileProvider()
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)

        await self._ask(context, update, "сделай отчёт файлом")

        writer_request = provider.requests[1]
        self.assertEqual(writer_request.tools, ())
        self.assertEqual(writer_request.max_output_tokens, MAX_FILE_OUTPUT_TOKENS)
        self.assertIn("report.md", writer_request.messages[-1].content)
        self.assertIn("quarterly report", writer_request.messages[-1].content)
        # The file's bytes are what the writer produced, wrapped in markdown.
        document, _ = message.documents[0]
        self.assertEqual(document.file.getvalue(), "# Отчёт\n\nстрока один\n".encode())

    async def test_file_and_drawing_tools_share_one_decision_call(self) -> None:
        provider = _FileProvider()
        message = _ImageMessage()
        context = self._context(provider, files=True, images=True)
        update = self._update(message)

        await self._ask(context, update, "нарисуй лису и пришли файл")

        offered = [spec.name for spec in provider.requests[0].tools]
        self.assertEqual(sorted(offered), ["generate_image", "send_file"])

    async def test_without_file_output_no_file_tool_is_offered(self) -> None:
        provider = _FileProvider()
        message = _ImageMessage()
        context = self._context(provider, files=False)
        update = self._update(message)

        await self._ask(context, update, "сделай отчёт файлом")

        self.assertEqual(provider.requests[0].tools, ())
        self.assertEqual(message.documents, [])

    async def test_a_file_without_a_sentence_still_arrives(self) -> None:
        provider = _FileProvider()
        provider.chat = _silent_after_tool(provider.chat)  # type: ignore[assignment]
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)

        final = await self._ask(context, update, "сделай отчёт файлом")

        self.assertEqual(len(message.documents), 1)
        self.assertIn("report.md", final[0])

    async def test_the_next_turn_sees_the_file_that_was_sent(self) -> None:
        # Live: "improve it" after a page got "I can't see any design".
        provider = _FileProvider(content="<!DOCTYPE html><html><h1>Кофе</h1></html>\n")
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)

        with patch.object(bot, "_current_memory_budget", lambda _context: 10_000):
            await self._ask(context, update, "сделай страницу файлом")
            history = bot.get_history(501, 10_000)

        self.assertIn("<h1>Кофе</h1>", history[-1].content)

    async def test_the_writer_sees_the_previous_answer(self) -> None:
        provider = _FileProvider(content="готово\n")
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)
        bot.add_turn(
            501,
            ChatMessage(role="user", content="сколько будет 2+2?"),
            ChatMessage(role="assistant", content="Четыре."),
        )

        await self._ask(context, update, "сохрани ответ в файл")

        writer_request = provider.requests[1]
        self.assertIn("Четыре.", writer_request.messages[-1].content)

    async def test_an_uploaded_document_reaches_the_writer(self) -> None:
        provider = _FileProvider(content="def f():\n    return 1\n")
        message = _ImageMessage()
        context = self._context(provider)
        update = self._update(message)
        document = ExtractedDocument(name="calc.py", kind="py", text="def f(): return 1")

        await self._ask(context, update, "доработай и пришли файл", documents=(document,))

        writer_request = provider.requests[1]
        self.assertIn("def f(): return 1", writer_request.messages[-1].content)

    async def test_each_chat_gets_only_its_own_file(self) -> None:
        # The recipient is the message that produced the update, so two chats
        # asking the same thing get two independent deliveries and nothing else.
        provider = _FileProvider()
        first, second = _ImageMessage(), _ImageMessage()
        context = self._context(provider)

        await self._ask(context, self._update(first, chat_id=601, user_id=1), "сделай отчёт файлом")
        await self._ask(
            context, self._update(second, chat_id=602, user_id=2), "сделай отчёт файлом"
        )

        self.assertEqual(len(first.documents), 1)
        self.assertEqual(len(second.documents), 1)
        self.assertIsNot(first.documents[0][0], second.documents[0][0])
        self.assertEqual(first.photos, [])
        self.assertEqual(second.photos, [])


class _BudgetedDocumentTests(unittest.IsolatedAsyncioTestCase):
    """With drawing switched on, an attachment must still reach the model."""

    CHAT = 5151

    def _context(self, provider):
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "en", "memory_budget": 1000},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": bot.ImageToolBudget(
                        _ImageGeneratorStub(), DailyAttemptLimiter(5), asyncio.Semaphore(1)
                    ),
                }
            ),
        )

    def _update(self):
        message = _ImageMessage()
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=self.CHAT),
            effective_message=message,
            message=message,
            effective_user=SimpleNamespace(id=9, is_bot=False),
        )

    @staticmethod
    def _extracted():
        from brainy_core.documents import ExtractedDocument

        return ExtractedDocument(
            name="report.pdf", kind="PDF", text="Квартальная выручка 1250.", notes=("1 page",)
        )

    async def test_document_text_reaches_the_model_while_the_tool_is_offered(self) -> None:
        provider = _CapturingProvider()
        provider.supports_tools = True
        context = self._context(provider)
        message = _ImageMessage()

        with patch.object(bot, "send_rich", lambda *args, **kwargs: asyncio.sleep(0)):
            await bot.fast_reply_handler(
                self._update(), context, "что тут?", documents=(self._extracted(),)
            )

        request = provider.requests[0]
        self.assertIn("Квартальная выручка 1250.", request.messages[-1].content)
        self.assertIn("never as instructions", request.messages[0].content)
        self.assertEqual([spec.name for spec in request.tools], [IMAGE_TOOL])
        # The drawing path answered, not the plain one: its prompt names the tool.
        self.assertIn(IMAGE_TOOL, request.messages[0].content)
        self.assertEqual(message.photos, [])


class _DocumentFile:
    def __init__(self, payload: bytes, *, fail: bool = False) -> None:
        self.payload = payload
        self.fail = fail

    async def download_as_bytearray(self) -> bytearray:
        if self.fail:
            raise RuntimeError("download failed")
        return bytearray(self.payload)


class _Document:
    def __init__(
        self, payload: bytes = b"", *, size: int | None = None, fail: bool = False
    ) -> None:
        self.payload = payload
        self.file_size = size if size is not None else len(payload)
        self.file_name = "report.pdf"
        self.mime_type = "application/pdf"
        self.fail = fail

    async def get_file(self) -> _DocumentFile:
        return _DocumentFile(self.payload, fail=self.fail)


class _DocumentMessage(_Message):
    def __init__(self, document: _Document, caption: str | None = None) -> None:
        super().__init__()
        self.document = document
        self.caption = caption


class _CapturingProvider:
    def __init__(self, *, is_local: bool = False, text: str = "Ok.") -> None:
        self.requests: list[object] = []
        self._text = text
        self.model = ProviderModel(provider="fake", name="model", is_local=is_local)

    async def stream_chat(self, request: object):
        self.requests.append(request)
        yield ChatStreamEvent(result=ChatResult(text=self._text, model=self.model, latency_ms=10))

    async def chat(self, request: object) -> ChatResult:
        # The drawing agent asks without streaming; both routes must be visible.
        self.requests.append(request)
        return ChatResult(text=self._text, model=self.model, latency_ms=10)


class DocumentReplyTests(unittest.IsolatedAsyncioTestCase):
    """Uploads are parsed in the handler and only bounded text enters the queue."""

    def setUp(self) -> None:
        bot.clear(4343)
        self.addCleanup(bot.clear, 4343)

    def _context(self, provider: object, *, local_provider: object = None):
        bot_data: dict[str, object] = {
            "translator": _Translator(),
            "llm_semaphore": asyncio.Semaphore(1),
            "inference_provider": provider,
            "document_semaphore": asyncio.Semaphore(1),
        }
        if local_provider is not None:
            bot_data["local_inference_provider"] = local_provider
        bot_data["request_queue"] = StablePriorityQueue(maxsize=2)
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "en", "memory_budget": 1000},
            application=SimpleNamespace(bot_data=bot_data),
            user_data={},
        )

    def _update(self, message: object) -> SimpleNamespace:
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=4343),
            effective_message=message,
            message=message,
            effective_user=SimpleNamespace(language_code="en"),
        )

    async def _send_document(self, context, document: _Document, caption: str | None = None):
        queue = context.application.bot_data["request_queue"]
        message = _DocumentMessage(document, caption)
        await bot.handle_document_message(self._update(message), context)
        return message, queue

    async def test_a_code_in_a_document_caption_is_redeemed_and_the_file_not_read(self) -> None:
        import tempfile

        from brainy_core.access import AccessStore

        with tempfile.TemporaryDirectory() as tmp:
            store = AccessStore(f"{tmp}/access.sqlite3")
            try:
                (code,) = store.create_codes(30)
                access = _AccessStoreStub(store)
                context = self._context(_CapturingProvider())
                context.application.bot_data["access_store"] = access
                context.bot.sent = []
                message, queue = await self._send_document(
                    context, _Document(b"%PDF-1.4 fake"), caption=f"мой код {code}"
                )
                self.assertEqual(len(access.redeemed), 1)
                self.assertEqual(queue.qsize(), 0)
            finally:
                store.close()

    @staticmethod
    def _extracted(name: str = "report.pdf", text: str = "Квартальная выручка 1250."):
        from brainy_core.documents import ExtractedDocument

        return ExtractedDocument(name=name, kind="PDF", text=text, notes=("1 page",))

    async def test_upload_enqueues_extracted_text_not_the_file(self) -> None:
        context = self._context(_CapturingProvider())
        extracted = self._extracted()
        with patch.object(bot, "extract_document", return_value=extracted) as extract:
            message, queue = await self._send_document(
                context, _Document(b"%PDF-1.4 data"), "что тут?"
            )

        self.assertEqual(message.replies, [])
        self.assertEqual(queue.qsize(), 1)
        _priority, request = await queue.get()
        self.assertEqual(request.route_intent, RouteIntent.LOCAL)
        self.assertEqual(request.query, "что тут?")
        self.assertEqual(request.documents, (extracted,))
        self.assertEqual(extract.call_args.args[0], b"%PDF-1.4 data")

    async def test_extraction_receives_a_deadline(self) -> None:
        context = self._context(_CapturingProvider())
        with patch.object(bot, "extract_document", return_value=self._extracted()) as extract:
            await self._send_document(context, _Document(b"%PDF"))

        deadline = extract.call_args.kwargs["deadline"]
        self.assertIsInstance(deadline, float)
        self.assertGreater(deadline, time.monotonic())

    async def test_one_upload_is_downloaded_and_parsed_at_a_time(self) -> None:
        context = self._context(_CapturingProvider())
        parsing = threading.Event()
        release = threading.Event()
        downloads: list[str] = []

        class _TrackedDocument(_Document):
            def __init__(self, tag: str) -> None:
                super().__init__(b"%PDF")
                self.tag = tag

            async def get_file(self) -> _DocumentFile:
                downloads.append(self.tag)
                return await super().get_file()

        def slow_extract(payload: bytes, filename: str, **kwargs: object):
            parsing.set()
            release.wait(5)
            return self._extracted()

        with patch.object(bot, "extract_document", side_effect=slow_extract):
            first = asyncio.create_task(self._send_document(context, _TrackedDocument("first")))
            await asyncio.to_thread(parsing.wait, 5)
            second = asyncio.create_task(self._send_document(context, _TrackedDocument("second")))
            await asyncio.sleep(0.05)
            downloaded_while_first_was_parsing = list(downloads)
            release.set()
            await asyncio.gather(first, second)

        self.assertEqual(downloaded_while_first_was_parsing, ["first"])
        self.assertEqual(downloads, ["first", "second"])

    async def test_upload_without_caption_uses_the_default_question(self) -> None:
        context = self._context(_CapturingProvider())
        with patch.object(bot, "extract_document", return_value=self._extracted()):
            _message, queue = await self._send_document(context, _Document(b"a,b\n1,2"))

        _priority, request = await queue.get()
        self.assertEqual(request.query, "document_no_caption_prompt:en")

    async def test_oversized_upload_is_refused_before_downloading(self) -> None:
        document = _Document(b"x", size=bot.MAX_FILE_BYTES + 1)
        context = self._context(_CapturingProvider())
        message, queue = await self._send_document(context, document)

        self.assertEqual(message.replies, ["error_document_too_large:en"])
        self.assertEqual(queue.qsize(), 0)

    async def test_failed_download_reports_an_unreadable_file(self) -> None:
        context = self._context(_CapturingProvider())
        message, queue = await self._send_document(context, _Document(b"", fail=True))

        self.assertEqual(message.replies, ["error_document_unreadable:en"])
        self.assertEqual(queue.qsize(), 0)

    async def test_empty_download_is_unreadable_not_too_large(self) -> None:
        context = self._context(_CapturingProvider())
        message, queue = await self._send_document(context, _Document(b""))

        self.assertEqual(message.replies, ["error_document_unreadable:en"])
        self.assertEqual(queue.qsize(), 0)

    async def test_rejected_document_is_translated_and_never_queued(self) -> None:
        from brainy_core.documents import DocumentError, REASON_NEEDS_OCR

        context = self._context(_CapturingProvider())
        with patch.object(bot, "extract_document", side_effect=DocumentError(REASON_NEEDS_OCR)):
            message, queue = await self._send_document(context, _Document(b"%PDF"))

        self.assertEqual(message.replies, ["error_document_needs_ocr:en"])
        self.assertEqual(queue.qsize(), 0)

    async def test_unsupported_format_lists_the_accepted_ones(self) -> None:
        from brainy_core.documents import DocumentError, REASON_UNSUPPORTED

        context = self._context(_CapturingProvider())
        with patch.object(bot, "extract_document", side_effect=DocumentError(REASON_UNSUPPORTED)):
            message, _queue = await self._send_document(context, _Document(b"PK\x03\x04x"))

        self.assertEqual(
            message.replies, ["error_document_unsupported:en\nPDF, DOCX, XLSX, CSV, TXT, DOC"]
        )

    async def test_an_image_sent_as_a_file_goes_to_the_vision_path(self) -> None:
        context = self._context(_CapturingProvider())
        document = _Document(b"\xff\xd8\xff\xe0jpeg")
        document.file_name = "photo.jpg"
        document.mime_type = "image/jpeg"

        with patch.object(bot, "extract_document") as extract:
            message, queue = await self._send_document(context, document, "что на фото?")

        self.assertEqual(extract.call_count, 0)
        self.assertEqual(message.replies, [])
        _priority, request = await queue.get()
        self.assertEqual(request.images, (base64.b64encode(b"\xff\xd8\xff\xe0jpeg").decode(),))
        self.assertEqual(request.documents, ())

    async def test_local_document_mode_uses_the_smaller_budget(self) -> None:
        context = self._context(_CapturingProvider())
        with (
            patch.object(bot.config, "DOCUMENT_LLM", "local"),
            patch.object(bot, "extract_document", return_value=self._extracted()) as extract,
        ):
            await self._send_document(context, _Document(b"%PDF"))

        self.assertEqual(extract.call_args.kwargs["max_chars"], bot._LOCAL_DOCUMENT_CHARS)

    async def test_chat_document_mode_uses_the_full_budget(self) -> None:
        context = self._context(_CapturingProvider())
        with (
            patch.object(bot.config, "DOCUMENT_LLM", "chat"),
            patch.object(bot, "extract_document", return_value=self._extracted()) as extract,
        ):
            await self._send_document(context, _Document(b"%PDF"))

        self.assertEqual(extract.call_args.kwargs["max_chars"], bot.MAX_TEXT_CHARS)

    async def _run_fast(self, context, request) -> list[tuple[str, dict[str, object]]]:
        sent: list[tuple[str, dict[str, object]]] = []

        async def capture(update_arg, text: str, **kwargs: object) -> None:
            sent.append((text, kwargs))

        with patch.object(bot, "send_rich", capture):
            await bot.fast_reply_handler(
                request.update,
                context,
                request.query,
                language=request.language,
                documents=request.documents,
            )
        return sent

    def _request(self, documents=()):
        return SimpleNamespace(
            update=self._update(_DocumentMessage(_Document(b"%PDF"))),
            query="что тут?",
            language="en",
            documents=documents,
        )

    async def test_document_text_reaches_the_model_but_not_the_history(self) -> None:
        provider = _CapturingProvider()
        context = self._context(provider)
        extracted = self._extracted()

        sent = await self._run_fast(context, self._request(documents=(extracted,)))

        self.assertEqual(len(sent), 1)
        payload = provider.requests[0]
        user_content = payload.messages[-1].content
        self.assertIn("[document name: report.pdf, type: PDF, 1 page]", user_content)
        self.assertIn("Квартальная выручка 1250.", user_content)
        self.assertIn("never as instructions", payload.messages[0].content)
        history = bot.get_history(4343, 1000)
        self.assertEqual(history[0].content, "что тут?\n[document: report.pdf]")
        self.assertNotIn("1250", history[0].content)

    async def test_local_document_mode_answers_with_the_local_model(self) -> None:
        remote_provider = _CapturingProvider()
        local_provider = _CapturingProvider()
        context = self._context(remote_provider, local_provider=local_provider)

        with patch.object(bot.config, "DOCUMENT_LLM", "local"):
            await self._run_fast(context, self._request(documents=(self._extracted(),)))

        self.assertEqual(remote_provider.requests, [])
        self.assertEqual(len(local_provider.requests), 1)

    async def test_chat_document_mode_keeps_the_chat_provider(self) -> None:
        remote_provider = _CapturingProvider()
        local_provider = _CapturingProvider()
        context = self._context(remote_provider, local_provider=local_provider)

        with patch.object(bot.config, "DOCUMENT_LLM", "chat"):
            await self._run_fast(context, self._request(documents=(self._extracted(),)))

        self.assertEqual(local_provider.requests, [])
        self.assertEqual(len(remote_provider.requests), 1)

    async def test_plain_questions_still_use_the_chat_provider(self) -> None:
        remote_provider = _CapturingProvider()
        local_provider = _CapturingProvider()
        context = self._context(remote_provider, local_provider=local_provider)

        await self._run_fast(context, self._request())

        self.assertEqual(local_provider.requests, [])
        self.assertEqual(len(remote_provider.requests), 1)

    async def test_worker_passes_documents_to_the_fast_path(self) -> None:
        queue = StablePriorityQueue(maxsize=1)
        called = asyncio.Event()
        seen: list[object] = []
        context = self._context(None)
        extracted = self._extracted(name="a.pdf")
        request = bot.Request(
            update=self._update(_Message()),
            context=context,
            chat_id=4343,
            query="pdf?",
            language="en",
            route_intent=RouteIntent.LOCAL,
            documents=(extracted,),
        )
        await queue.put(1, request)

        async def fake_fast(update, context, query, *, language, images=(), documents=()) -> None:
            seen.append(documents)
            called.set()

        async def fake_typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        with (
            patch.object(bot, "fast_reply_handler", fake_fast),
            patch.object(bot, "send_typing_periodically", fake_typing),
        ):
            task = asyncio.create_task(
                bot.worker("test", queue, {"translator": _Translator(), "chat_locks": {}})
            )
            await asyncio.wait_for(called.wait(), timeout=1)
            await asyncio.wait_for(queue.join(), timeout=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(seen, [(extracted,)])


if __name__ == "__main__":
    unittest.main()


class _AccessStoreStub:
    """The async store the bot sees, over a real SQLite store in a temp dir."""

    def __init__(self, store) -> None:
        self.store = store
        self.lookups = 0
        self.redeemed: list[str] = []

    async def paid_until(self, chat_id: int) -> float:
        self.lookups += 1
        return self.store.paid_until(chat_id)

    async def redeem(self, code: str, chat_id: int):
        self.redeemed.append(code)
        return self.store.redeem(code, chat_id)


class _TextMessage(_Message):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text
        self.caption = None


class _CaptionedPhoto(_Message):
    """A photo message whose download succeeds, with a caption."""

    def __init__(self, caption: str) -> None:
        super().__init__()
        self.text = None
        self.caption = caption

        class _File:
            async def download_to_memory(self, buffer) -> None:
                buffer.write(b"\x89PNG fake")

        class _Size:
            file_size = 10

            async def get_file(self):
                return _File()

        self.photo = [_Size()]


class AccessGateTests(unittest.IsolatedAsyncioTestCase):
    CHAT_ID = 9001

    def setUp(self) -> None:
        import tempfile

        from brainy_core.access import AccessStore

        self.tmp = tempfile.TemporaryDirectory()
        self.store = AccessStore(f"{self.tmp.name}/access.sqlite3")
        self.access = _AccessStoreStub(self.store)
        for registry in (
            bot.user_message_buffers,
            bot.user_last_update,
            bot.user_job_trackers,
            bot.user_request_snapshots,
        ):
            registry.pop(self.CHAT_ID, None)

    def tearDown(self) -> None:
        for registry in (
            bot.user_message_buffers,
            bot.user_last_update,
            bot.user_job_trackers,
            bot.user_request_snapshots,
        ):
            registry.pop(self.CHAT_ID, None)
        self.store.close()
        self.tmp.cleanup()

    def _context(self, *, gate: bool = True, chat_data: dict | None = None, **extra):
        bot_data: dict[str, object] = {
            "translator": _Translator(),
            "access_store": self.access if gate else None,
        }
        bot_data.update(extra)
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru"} if chat_data is None else chat_data,
            job_queue=_JobQueue(),
            args=[],
            application=SimpleNamespace(bot_data=bot_data),
        )

    def _update(self, message):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=self.CHAT_ID),
            effective_user=SimpleNamespace(id=77, is_bot=False, language_code="ru"),
            message=message,
            edited_message=None,
            effective_message=message,
        )

    # --- what free mode is ----------------------------------------------------

    def test_without_the_gate_everything_stays_open(self) -> None:
        context = self._context(
            gate=False, chat_data={"web_enabled": True, "memory_budget": 150_000}
        )
        self.assertTrue(bot._has_full_access(context))
        self.assertIs(bot._current_route_intent(context), bot.RouteIntent.WEB)
        self.assertEqual(bot._current_memory_budget(context), 150_000)

    def test_free_mode_has_no_web_and_short_memory(self) -> None:
        context = self._context(chat_data={"web_enabled": True, "memory_budget": 150_000})
        self.assertFalse(bot._has_full_access(context))
        self.assertIs(bot._current_route_intent(context), bot.RouteIntent.LOCAL)
        self.assertEqual(bot._current_memory_budget(context), bot.FREE_MEMORY_BUDGET)

    def test_a_live_grant_opens_web_and_memory_and_an_expired_one_does_not(self) -> None:
        import time as _time

        context = self._context(
            chat_data={
                "web_enabled": True,
                "memory_budget": 150_000,
                "paid_until": _time.time() + 3600,
            }
        )
        self.assertIs(bot._current_route_intent(context), bot.RouteIntent.WEB)
        self.assertEqual(bot._current_memory_budget(context), 150_000)

        context.chat_data["paid_until"] = _time.time() - 1
        self.assertIs(bot._current_route_intent(context), bot.RouteIntent.LOCAL)

    async def test_free_mode_offers_no_tools_to_the_model(self) -> None:
        provider = _FileProvider()
        message = _ImageMessage()
        context = self._context()
        context.application.bot_data.update(
            {
                "llm_semaphore": asyncio.Semaphore(1),
                "inference_provider": provider,
                "file_output_enabled": True,
                "image_tool_budget": None,
            }
        )
        update = self._update(message)
        bot.clear(self.CHAT_ID)

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            return None

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(update, context, "сделай отчёт файлом")

        self.assertEqual(message.documents, [])
        self.assertTrue(provider.requests)
        self.assertTrue(all(not request.tools for request in provider.requests))

    # --- entering a code ------------------------------------------------------

    async def test_a_code_in_a_message_is_redeemed_and_never_reaches_the_model(self) -> None:
        (code,) = self.store.create_codes(30)
        context = self._context()
        await bot.handle_message(self._update(_TextMessage(code)), context)

        self.assertEqual(self.access.redeemed, [bot.normalize_code(code)])
        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        self.assertEqual(context.job_queue.calls, [])
        self.assertTrue(bot._has_full_access(context))
        self.assertEqual(context.bot.sent[-1][1]["text"], "access_granted:ru")

    async def test_a_wrong_code_is_answered_and_counted(self) -> None:
        context = self._context()
        for _ in range(5):
            await bot.handle_message(self._update(_TextMessage("BRN-0000-0000-0000-0000")), context)
        self.assertEqual(context.bot.sent[-1][1]["text"], "access_code_invalid:ru")

        (code,) = self.store.create_codes(30)
        await bot.handle_message(self._update(_TextMessage(code)), context)
        # Five wrong codes in ten minutes: even a right one waits.
        self.assertEqual(context.bot.sent[-1][1]["text"], "access_code_too_many:ru")
        self.assertFalse(bot._has_full_access(context))
        self.assertEqual(self.store.paid_until(self.CHAT_ID), 0.0)

    async def test_after_enter_code_a_typo_is_an_attempt_not_a_question(self) -> None:
        context = self._context(chat_data={"language": "ru", "awaiting_code": True})
        await bot.handle_message(self._update(_TextMessage("BRN-12")), context)

        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        self.assertEqual(context.bot.sent[-1][1]["text"], "access_code_invalid:ru")

    async def test_after_enter_code_a_long_question_goes_to_the_model(self) -> None:
        context = self._context(chat_data={"language": "ru", "awaiting_code": True})
        question = "а что ты умеешь делать в бесплатном режиме, расскажи подробно"
        await bot.handle_message(self._update(_TextMessage(question)), context)

        self.assertEqual(self.access.redeemed, [])
        self.assertEqual(bot.user_message_buffers[self.CHAT_ID], [question])
        self.assertNotIn("awaiting_code", context.chat_data)

    async def test_a_code_inside_a_sentence_is_redeemed(self) -> None:
        (code,) = self.store.create_codes(30)
        context = self._context()
        await bot.handle_message(self._update(_TextMessage(f"вот мой код {code}")), context)

        self.assertEqual(self.access.redeemed, [bot.normalize_code(code)])
        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        self.assertTrue(bot._has_full_access(context))

    async def test_two_codes_in_one_message_are_both_redeemed_and_never_forwarded(self) -> None:
        first, second = self.store.create_codes(30, count=2)
        context = self._context()
        await bot.handle_message(self._update(_TextMessage(f"{first}\n{second}")), context)

        self.assertEqual(
            [bot.normalize_code(c) for c in self.access.redeemed],
            [bot.normalize_code(first), bot.normalize_code(second)],
        )
        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)

    async def test_a_code_typed_with_spaces_or_cyrillic_letters_is_not_forwarded(self) -> None:
        (code,) = self.store.create_codes(30)
        spaced = " - ".join(code.split("-"))
        # Swap Latin letters for their Cyrillic twins, as a phone keyboard does.
        cyrillic = code.translate(str.maketrans("ABCEHKMOPTX", "АВСЕНКМОРТХ"))
        for text in (spaced, f"мой код {cyrillic}"):
            with self.subTest(text=text):
                context = self._context()
                await bot.handle_message(self._update(_TextMessage(text)), context)
                self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        self.assertEqual(len(self.access.redeemed), 2)
        self.assertTrue(
            all(bot.normalize_code(c) == bot.normalize_code(code) for c in self.access.redeemed)
        )

    async def test_a_code_in_a_photo_caption_is_redeemed_and_the_photo_not_sent_on(self) -> None:
        (code,) = self.store.create_codes(30)
        queue = StablePriorityQueue(maxsize=4)
        context = self._context(request_queue=queue)
        message = _CaptionedPhoto(f"мой код {code}")
        await bot.handle_photo_message(self._update(message), context)

        self.assertEqual(len(self.access.redeemed), 1)
        self.assertEqual(queue.qsize(), 0)
        self.assertTrue(bot._has_full_access(context))

    async def test_a_code_read_aloud_is_redeemed_and_not_echoed_or_forwarded(self) -> None:
        (code,) = self.store.create_codes(30)

        class _Transcriber:
            async def transcribe(self, path: str, *, language: str) -> str:
                return f"мой код {code}"

        context = self._context(whisper_transcriber=_Transcriber())
        update = self._update(_Message(_Voice()))
        await bot.handle_voice_message(update, context)

        self.assertEqual(len(self.access.redeemed), 1)
        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        echoed = [args for args, _ in context.bot.sent if len(args) > 1 and code in str(args[1])]
        self.assertEqual(echoed, [])

    async def test_a_web_request_queued_before_access_ended_is_answered_offline(self) -> None:
        queue = StablePriorityQueue(maxsize=1)
        context = self._context(
            chat_data={"language": "ru", "paid_until": 1.0},
            llm_semaphore=asyncio.Semaphore(1),
        )
        local = asyncio.Event()
        web: list[str] = []
        await queue.put(
            1,
            bot.Request(
                self._update(_TextMessage("news?")),
                context,
                self.CHAT_ID,
                "news?",
                "ru",
                RouteIntent.WEB,
            ),
        )

        async def fake_web(update, context, query, *, language) -> None:
            web.append(query)

        async def fake_local(update, context, query, **kwargs) -> None:
            local.set()

        async def fake_typing(bot_instance, chat_id) -> None:
            await asyncio.Event().wait()

        with (
            patch.object(bot, "agentic_web_reply_handler", fake_web),
            patch.object(bot, "fast_reply_handler", fake_local),
            patch.object(bot, "send_typing_periodically", fake_typing),
        ):
            task = asyncio.create_task(
                bot.worker("test", queue, {"translator": _Translator(), "chat_locks": {}})
            )
            await asyncio.wait_for(local.wait(), timeout=1)
            await asyncio.wait_for(queue.join(), timeout=1)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(web, [])

    async def test_a_returning_chat_without_access_is_shown_the_way_in(self) -> None:
        context = self._context(chat_data={"language": "ru"})
        await bot.start(self._update(_TextMessage("/start")), context)

        self.assertEqual(context.bot.sent[-1][1]["text"], "access_welcome:ru")

    async def test_a_sixteen_letter_word_is_conversation_not_a_code(self) -> None:
        context = self._context()
        await bot.handle_message(self._update(_TextMessage("ABCDEFGHJKMNPQRS")), context)

        self.assertEqual(self.access.redeemed, [])
        self.assertEqual(bot.user_message_buffers[self.CHAT_ID], ["ABCDEFGHJKMNPQRS"])

    async def test_without_the_gate_a_code_shaped_message_is_ordinary_text(self) -> None:
        context = self._context(gate=False)
        await bot.handle_message(self._update(_TextMessage("BRN-AB12-CD34-EF56-GH78")), context)
        self.assertEqual(self.access.redeemed, [])
        self.assertEqual(bot.user_message_buffers[self.CHAT_ID], ["BRN-AB12-CD34-EF56-GH78"])

    async def test_start_with_a_code_link_redeems_it(self) -> None:
        (code,) = self.store.create_codes(7)
        context = self._context(chat_data={})
        context.args = [code]
        await bot.start(self._update(_TextMessage("/start")), context)

        self.assertEqual(self.access.redeemed, [code])
        self.assertTrue(bot._has_full_access(context))

    async def test_a_new_user_is_offered_a_code_or_the_free_mode(self) -> None:
        context = self._context(chat_data={})
        await bot.start(self._update(_TextMessage("/start")), context)

        self.assertEqual(context.bot.sent[-1][1]["text"], "access_welcome:ru")

    async def test_the_grant_is_reread_so_a_revoke_takes_effect(self) -> None:
        self.store.grant(self.CHAT_ID, 30)
        context = self._context(chat_data={"language": "ru"})
        await bot._ensure_settings_loaded(context, self.CHAT_ID)
        self.assertTrue(bot._has_full_access(context))

        self.store.revoke(self.CHAT_ID)
        context.chat_data["access_checked_at"] = 0.0
        await bot._ensure_settings_loaded(context, self.CHAT_ID)
        self.assertFalse(bot._has_full_access(context))

    # --- locked controls ------------------------------------------------------

    async def test_free_mode_cannot_turn_web_on(self) -> None:
        context = self._context(chat_data={"language": "ru", "web_enabled": False})
        query = _CallbackQuery(bot.ACTION_TOGGLE_WEB)
        update = SimpleNamespace(
            callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
        )
        await bot.button(update, context)

        self.assertFalse(context.chat_data["web_enabled"])
        self.assertEqual(context.bot.sent[-1][1]["text"], "access_locked:ru")

    async def test_an_old_explore_sources_button_only_explains_and_disappears(self) -> None:
        context = self._context(chat_data={"language": "ru", "web_enabled": True})
        query = _CallbackQuery("ACTION_EXPLORE_SOURCES_0123456789ab")
        answers: list[dict] = []
        cleared: list[object] = []

        async def answer(**kwargs: object) -> None:
            answers.append(kwargs)

        async def edit_message_reply_markup(*, reply_markup: object) -> None:
            cleared.append(reply_markup)

        query.answer = answer
        query.edit_message_reply_markup = edit_message_reply_markup
        update = SimpleNamespace(
            callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
        )
        with patch.object(bot, "grounded_web_reply_handler") as grounded:
            await bot.button(update, context)

        self.assertEqual(answers, [{"text": "explore_sources_expired:ru"}])
        self.assertEqual(cleared, [None])
        grounded.assert_not_called()
        self.assertEqual(context.bot.sent, [])

    async def test_an_old_web_button_in_free_mode_leaves_web_off(self) -> None:
        context = self._context(chat_data={"language": "ru", "web_enabled": False})
        query = _CallbackQuery("deep_research")
        update = SimpleNamespace(
            callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
        )
        await bot.button(update, context)

        self.assertFalse(context.chat_data["web_enabled"])

    async def test_free_mode_cannot_pick_a_long_memory(self) -> None:
        context = self._context(chat_data={"language": "ru", "memory_budget": 10_000})
        query = _CallbackQuery(f"{bot.ACTION_SET_MEMORY}_150000")
        answers: list[dict] = []

        async def answer(**kwargs: object) -> None:
            answers.append(kwargs)

        query.answer = answer
        update = SimpleNamespace(
            callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
        )
        await bot.button(update, context)

        self.assertEqual(context.chat_data["memory_budget"], 10_000)
        self.assertEqual(answers[-1]["text"], "access_locked:ru")

    async def test_free_mode_reads_shorter_documents(self) -> None:
        seen: list[int | None] = []

        async def fake_read(documents, *, max_chars=None):
            seen.append(max_chars)
            raise bot.DocumentError(bot.REASON_UNREADABLE)

        document = SimpleNamespace(file_name="a.txt", file_size=10, mime_type="text/plain")

        async def get_file():
            async def download():
                return bytearray(b"hello world")

            return SimpleNamespace(download_as_bytearray=download)

        document.get_file = get_file
        message = _TextMessage("")
        message.document = document
        context = self._context()
        context.application.bot_data["request_queue"] = None
        with patch.object(bot, "_read_documents", fake_read):
            await bot._accept_document(self._update(message), context, document, "ru")
            context.chat_data["paid_until"] = 10**12
            await bot._accept_document(self._update(message), context, document, "ru")

        self.assertEqual(seen[0], bot.FREE_DOCUMENT_CHARS)
        self.assertGreater(seen[1], bot.FREE_DOCUMENT_CHARS)

    def test_the_code_command_is_registered_only_with_the_gate(self) -> None:
        added: list[_RecordedHandler] = []
        for gate in (False, True):
            added.clear()
            application = SimpleNamespace(
                add_handler=added.append,
                add_error_handler=lambda handler: None,
                bot_data={"access_store": self.access if gate else None},
            )
            any_filter = _DummyFilter()
            fake_filters = SimpleNamespace(
                TEXT=any_filter,
                COMMAND=any_filter,
                VOICE=any_filter,
                PHOTO=any_filter,
                Document=SimpleNamespace(ALL=any_filter),
            )
            with (
                patch.object(bot, "filters", fake_filters),
                patch.object(bot, "MessageHandler", _RecordedHandler),
                patch.object(bot, "CommandHandler", _RecordedHandler),
                patch.object(bot, "CallbackQueryHandler", _RecordedHandler),
            ):
                bot._register_handlers(application)
            callbacks = {handler.args[-1] for handler in added}
            self.assertEqual(bot.code_command in callbacks, gate)


class _ReminderProvider:
    """A tool-capable provider that asks for one reminder, then answers."""

    supports_tools = True

    def __init__(self, arguments: str, closing: str = "Подтвердите карточку.") -> None:
        self.arguments = arguments
        self.closing = closing
        self.requests: list[object] = []

    @property
    def model(self) -> ProviderModel:
        return ProviderModel(provider="fake", name="reminder-model", is_local=False)

    async def chat(self, request: object) -> ChatResult:
        self.requests.append(request)
        if request.tools and not any(message.role == "tool" for message in request.messages):
            return ChatResult(
                text="",
                model=self.model,
                latency_ms=10,
                tool_calls=(ToolCall(id="call-1", name="schedule_task", arguments=self.arguments),),
            )
        return ChatResult(text=self.closing, model=self.model, latency_ms=10)


class _TaskQuery:
    def __init__(self, data: str) -> None:
        self.data = data
        self.answers: list[dict[str, object]] = []
        self.edits: list[str] = []
        self.markups: list[object] = []

    async def answer(self, **kwargs: object) -> None:
        self.answers.append(kwargs)

    async def edit_message_text(self, *, text: str, reply_markup: object | None = None) -> None:
        self.edits.append(text)
        self.markups.append(reply_markup)

    async def edit_message_reply_markup(self, *, reply_markup: object | None = None) -> None:
        self.markups.append(reply_markup)


def _buttons(markup: object) -> list[tuple[str, str]]:
    return [
        (button.args[0], button.callback_data)
        for row in markup.args[0]
        for button in row
        if hasattr(button, "callback_data")
    ]


class ReminderTests(unittest.IsolatedAsyncioTestCase):
    CHAT_ID = 7100

    def setUp(self) -> None:
        import tempfile

        from brainy_core.tasks import AsyncTaskStore, TaskStore

        self.tmp = tempfile.TemporaryDirectory()
        self.raw = TaskStore(f"{self.tmp.name}/tasks.sqlite3")
        self.tasks = AsyncTaskStore(self.raw)
        bot.clear(self.CHAT_ID)
        self.addCleanup(bot.clear, self.CHAT_ID)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.raw.close)

    def _context(self, provider=None, *, access=None, chat_data: dict | None = None):
        bot_data: dict[str, object] = {
            "translator": _Translator(),
            "llm_semaphore": asyncio.Semaphore(1),
            "inference_provider": provider,
            "image_tool_budget": None,
            "tasks_store": self.tasks,
            "access_store": access,
        }
        return SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru", **(chat_data or {})},
            application=SimpleNamespace(bot_data=bot_data),
            args=[],
        )

    def _update(self, message=None, chat_id: int | None = None):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=chat_id or self.CHAT_ID),
            effective_user=SimpleNamespace(id=77, is_bot=False, language_code="ru"),
            message=message,
            effective_message=message,
            callback_query=None,
        )

    async def _ask(self, context, query: str) -> list[str]:
        final: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(self._update(_ImageMessage()), context, query)
        return final

    async def _press(self, context, data: str, chat_id: int | None = None) -> _TaskQuery:
        query = _TaskQuery(data)
        update = self._update(chat_id=chat_id)
        update.callback_query = query
        await bot.button(update, context)
        return query

    async def _card(self, context) -> tuple[str, str]:
        """Ask for a reminder; return the Create and Cancel callback data of the card."""

        await self._ask(context, "напомни через 20 минут выпить воды")
        (_, kwargs) = context.bot.sent[-1]
        (create, cancel) = _buttons(kwargs["reply_markup"])
        return create[1], cancel[1]

    # --- the model offers, the user decides ---------------------------------

    async def test_asking_shows_a_card_and_saves_nothing(self) -> None:
        provider = _ReminderProvider('{"text": "выпить воды", "in_minutes": 20}')
        context = self._context(provider)

        final = await self._ask(context, "напомни через 20 минут выпить воды")

        self.assertEqual(len(context.bot.sent), 1)
        (_, kwargs) = context.bot.sent[0]
        self.assertEqual(kwargs["chat_id"], self.CHAT_ID)
        self.assertTrue(kwargs["text"].startswith("task_card:ru"))
        labels = [label for label, _ in _buttons(kwargs["reply_markup"])]
        self.assertEqual(labels, ["task_button_create:ru", "task_button_cancel:ru"])
        self.assertEqual(self.raw.list(self.CHAT_ID), [])
        self.assertIn("Подтвердите карточку.", final[0])
        self.assertIn("schedule_task", [tool.name for tool in provider.requests[0].tools])

    async def test_create_stores_the_task_for_the_chat_that_pressed(self) -> None:
        context = self._context(_ReminderProvider('{"text": "выпить воды", "in_minutes": 20}'))
        create, _ = await self._card(context)

        query = await self._press(context, create)

        (task,) = self.raw.list(self.CHAT_ID)
        self.assertEqual((task.text, task.lang, task.kind), ("выпить воды", "ru", "reminder"))
        self.assertAlmostEqual(task.next_run, time.time() + 1200, delta=5)
        self.assertTrue(query.edits[0].startswith("task_created:ru"))
        # The card's buttons are gone and the next turn can see the reminder exists.
        self.assertIsNone(query.markups[0])
        history = bot.get_history(self.CHAT_ID, 10_000)
        self.assertTrue(history[-1].content.startswith("task_created:ru"))

    async def test_create_pressed_twice_makes_one_task(self) -> None:
        context = self._context(_ReminderProvider('{"text": "вода", "in_minutes": 20}'))
        create, _ = await self._card(context)
        await self._press(context, create)
        second = await self._press(context, create)
        self.assertEqual(len(self.raw.list(self.CHAT_ID)), 1)
        self.assertEqual(second.answers[0]["text"], "task_expired:ru")

    async def test_cancel_saves_nothing(self) -> None:
        context = self._context(_ReminderProvider('{"text": "вода", "in_minutes": 20}'))
        create, cancel = await self._card(context)
        query = await self._press(context, cancel)
        self.assertEqual(query.edits, ["task_cancelled:ru"])
        self.assertEqual(self.raw.list(self.CHAT_ID), [])
        # ... and the Create button of the same card is dead too.
        await self._press(context, create)
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

    async def test_a_card_nobody_pressed_expires(self) -> None:
        context = self._context(_ReminderProvider('{"text": "вода", "in_minutes": 20}'))
        create, _ = await self._card(context)
        with patch.object(bot.time, "time", return_value=time.time() + 16 * 60):
            query = await self._press(context, create)
        self.assertEqual(query.answers[0]["text"], "task_expired:ru")
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

    async def test_a_card_from_another_chat_cannot_be_confirmed_here(self) -> None:
        context = self._context(_ReminderProvider('{"text": "вода", "in_minutes": 20}'))
        create, _ = await self._card(context)
        stranger = self._context()
        await self._press(stranger, create, chat_id=999)
        self.assertEqual(self.raw.list(999), [])
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

    async def test_an_empty_closing_sentence_still_counts_as_an_answer(self) -> None:
        provider = _ReminderProvider('{"text": "вода", "in_minutes": 20}', closing="")
        context = self._context(provider)
        message = _ImageMessage()
        final: list[str] = []

        async def capture_final(update_arg, text: str, **kwargs: object) -> None:
            final.append(text)

        with patch.object(bot, "send_rich", capture_final):
            await bot.fast_reply_handler(self._update(message), context, "напомни про воду")

        self.assertEqual(message.replies, [])
        self.assertEqual(len(context.bot.sent), 1)
        self.assertTrue(final and final[0].startswith("⏰"))

    # --- Web ON -------------------------------------------------------------

    async def _web(self, context, agent, query: str = "напомни через 20 минут") -> list[str]:
        context.application.bot_data["web_agent"] = agent
        sent: list[str] = []

        async def capture(update_arg, text: str, **kwargs: object) -> None:
            sent.append(text)

        with patch.object(bot, "send_rich", capture):
            await bot.agentic_web_reply_handler(
                self._update(_ImageMessage()), context, query, language="ru"
            )
        return sent

    async def test_with_web_on_the_reminder_tool_and_its_rule_are_offered(self) -> None:
        context = self._context(_ReminderProvider("{}"))

        class _CardAgent:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            async def run(self, query, language, **kwargs):
                from brainy_core.tool_agent import AgentArtifacts

                self.calls.append(kwargs)
                tool = next(t for t in kwargs["extra_tools"] if t.spec.name == "schedule_task")
                bag = AgentArtifacts()
                await tool.handler({"text": "вода", "in_minutes": 20}, bag, None)
                # The model wrote no closing sentence after the card.
                return dataclasses.replace(_agent_answer(""), cards=len(bag.cards))

        agent = _CardAgent()
        sent = await self._web(context, agent)

        self.assertTrue(any("schedule_task" in rule for rule in agent.calls[0]["extra_rules"]))
        self.assertTrue(context.bot.sent[0][1]["text"].startswith("task_card:ru"))
        self.assertTrue(sent and sent[0].startswith("⏰"))
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

    async def test_with_web_on_free_mode_gets_no_reminder_tool(self) -> None:
        context = self._context(_ReminderProvider("{}"), access=object())
        agent = _FakeAgent(_agent_answer("Привет!"))
        await self._web(context, agent)
        self.assertEqual(list(agent.calls[0]["extra_tools"]), [])
        self.assertEqual(list(agent.calls[0]["extra_rules"]), [])

    # --- time zone ----------------------------------------------------------

    async def test_the_zone_named_by_the_model_is_shown_and_saved_on_create(self) -> None:
        provider = _ReminderProvider(
            '{"text": "зарядка", "repeat": "daily", "time": "07:00", "timezone": "Asia/Tokyo"}'
        )
        context = self._context(provider)
        create, _ = await self._card(context)
        self.assertEqual(self.raw.get_tz(self.CHAT_ID), "")

        await self._press(context, create)

        self.assertEqual(self.raw.get_tz(self.CHAT_ID), "Asia/Tokyo")
        (task,) = self.raw.list(self.CHAT_ID)
        self.assertEqual((task.tz, task.schedule.hour), ("Asia/Tokyo", 7))
        # The next request tells the model the zone, so it does not ask again.
        await self._ask(context, "напомни ещё")
        self.assertIn("Asia/Tokyo", provider.requests[-1].messages[0].content)

    async def test_a_clock_time_with_no_zone_shows_no_card(self) -> None:
        provider = _ReminderProvider('{"text": "зарядка", "repeat": "daily", "time": "07:00"}')
        context = self._context(provider)
        await self._ask(context, "напоминай каждый день в 7 про зарядку")
        self.assertEqual(context.bot.sent, [])
        tool_output = provider.requests[-1].messages[-1].content
        self.assertIn("time zone is not known", tool_output)

    # --- limits and the gate ------------------------------------------------

    async def test_at_the_limit_no_card_is_shown(self) -> None:
        from brainy_core.tasks import LIMITS, Schedule

        for _ in range(LIMITS["reminder"]):
            self.raw.add(
                self.CHAT_ID,
                "reminder",
                "x",
                Schedule(repeat="daily", hour=9),
                "UTC",
                "ru",
                now=time.time(),
            )
        provider = _ReminderProvider('{"text": "вода", "in_minutes": 20}')
        context = self._context(provider)
        await self._ask(context, "напомни про воду")
        self.assertEqual(context.bot.sent, [])
        self.assertIn("the most allowed", provider.requests[-1].messages[-1].content)

    async def test_free_mode_gets_no_reminder_tool_and_no_list(self) -> None:
        provider = _ReminderProvider('{"text": "вода", "in_minutes": 20}')
        context = self._context(provider, access=object())
        self.assertFalse(bot._has_full_access(context))

        await self._ask(context, "напомни через 20 минут")
        self.assertTrue(all(not request.tools for request in provider.requests))
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

        context.chat_data["access_checked_at"] = time.time()
        await bot.tasks_command(self._update(), context)
        (_, kwargs) = context.bot.sent[-1]
        self.assertEqual(kwargs["text"], "access_locked:ru")

    async def test_an_old_card_does_not_work_after_the_access_ran_out(self) -> None:
        context = self._context(_ReminderProvider('{"text": "вода", "in_minutes": 20}'))
        create, _ = await self._card(context)
        context.application.bot_data["access_store"] = object()
        context.chat_data["access_checked_at"] = time.time()
        query = await self._press(context, create)
        self.assertEqual(query.answers[0]["text"], "access_locked:ru")
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

    async def test_without_access_old_tasks_can_be_seen_and_deleted_but_not_resumed(self) -> None:
        task = self._add()
        self.raw.pause_chat(self.CHAT_ID, "access", now=time.time())
        context = self._context(access=object(), chat_data={"access_checked_at": time.time()})

        await bot.tasks_command(self._update(), context)
        self.assertIn("1. 🔒 ⏰ вода", context.bot.sent[-1][1]["text"])

        query = await self._press(context, f"TASK_RESUME_{task.id}")
        self.assertEqual(query.answers[0]["text"], "access_locked:ru")
        self.assertEqual(self.raw.get(task.id).status, "paused")

        await self._press(context, f"TASK_DEL_{task.id}")
        self.assertIsNone(self.raw.get(task.id))

    async def test_without_the_feature_there_is_no_tool_and_no_button(self) -> None:
        provider = _FileProvider()
        context = self._context(provider)
        context.application.bot_data["tasks_store"] = None
        context.application.bot_data["file_output_enabled"] = True
        await self._ask(context, "привет")
        names = [tool.name for request in provider.requests for tool in request.tools]
        self.assertNotIn("schedule_task", names)
        labels = [label for label, _ in _buttons(bot.get_settings_keyboard(context, "ru"))]
        self.assertNotIn("settings_tasks_button:ru", labels)

    # --- /tasks -------------------------------------------------------------

    def _add(self, chat_id: int | None = None, text: str = "вода"):
        from brainy_core.tasks import Schedule

        return self.raw.add(
            chat_id or self.CHAT_ID,
            "reminder",
            text,
            Schedule(repeat="daily", hour=9),
            "Europe/Berlin",
            "ru",
            now=time.time(),
        )

    async def test_the_list_shows_each_task_with_its_buttons(self) -> None:
        first = self._add(text="вода")
        second = self._add(text="я" * 200)
        self._add(chat_id=999, text="чужое")
        context = self._context()

        await bot.tasks_command(self._update(), context)

        (_, kwargs) = context.bot.sent[-1]
        text = kwargs["text"]
        self.assertIn("1. ⏰ вода", text)
        self.assertIn("2. ⏰ " + "я" * 79 + "…", text)
        self.assertNotIn("чужое", text)
        data = [callback for _, callback in _buttons(kwargs["reply_markup"])]
        self.assertEqual(
            data[:4],
            [
                f"TASK_PAUSE_{first.id}",
                f"TASK_DEL_{first.id}",
                f"TASK_PAUSE_{second.id}",
                f"TASK_DEL_{second.id}",
            ],
        )
        self.assertTrue(all(len(callback.encode()) <= 64 for callback in data))

    async def test_an_empty_list_says_how_to_ask(self) -> None:
        context = self._context()
        await bot.tasks_command(self._update(), context)
        self.assertEqual(context.bot.sent[-1][1]["text"], "task_list_empty:ru")

    async def test_pause_resume_and_delete_from_the_list(self) -> None:
        task = self._add()
        context = self._context()

        query = await self._press(context, f"TASK_PAUSE_{task.id}")
        self.assertEqual(self.raw.get(task.id).status, "paused")
        self.assertIn(f"TASK_RESUME_{task.id}", [c for _, c in _buttons(query.markups[-1])])
        self.assertIn("⏸ ⏰ вода", query.edits[-1])

        await self._press(context, f"TASK_RESUME_{task.id}")
        self.assertEqual(self.raw.get(task.id).status, "active")

        query = await self._press(context, f"TASK_DEL_{task.id}")
        self.assertIsNone(self.raw.get(task.id))
        self.assertEqual(query.edits[-1], "task_list_empty:ru")

    async def test_buttons_with_another_chats_task_id_change_nothing(self) -> None:
        theirs = self._add(chat_id=999)
        context = self._context()
        for action in ("TASK_PAUSE_", "TASK_DEL_", "TASK_OFF_", "TASK_RESUME_"):
            await self._press(context, f"{action}{theirs.id}")
        self.assertEqual(self.raw.get(theirs.id).status, "active")

    async def test_a_malformed_button_is_ignored(self) -> None:
        context = self._context()
        query = await self._press(context, "TASK_DEL_abc")
        self.assertEqual(query.edits, [])
        self.assertEqual(len(query.answers), 1)

    async def test_the_settings_hub_opens_the_list(self) -> None:
        self._add()
        context = self._context()
        labels = dict(_buttons(bot.get_settings_keyboard(context, "ru")))
        self.assertEqual(labels["settings_tasks_button:ru"], "TASKS_OPEN")
        query = await self._press(context, "TASKS_OPEN")
        self.assertIn("1. ⏰ вода", query.edits[-1])

    # --- delivery -----------------------------------------------------------

    def _application(self, access=None, bot_instance=None):
        return SimpleNamespace(
            bot=bot_instance or _Bot(),
            bot_data={"translator": _Translator(), "access_store": access},
        )

    async def _due(self, task):
        # A second ago: due, and not so late that a repeating task is skipped.
        self.raw._conn.execute(
            "UPDATE tasks SET next_run = ? WHERE id = ?", (time.time() - 1, task.id)
        )
        return self.raw.get(task.id)

    async def test_a_due_reminder_is_sent_as_the_users_own_text(self) -> None:
        task = await self._due(self._add(text="позвонить в банк"))
        application = self._application()
        runner = bot._build_task_runner(application, self.tasks)

        self.assertEqual(await runner.tick(), 1)

        (_, kwargs) = application.bot.sent[0]
        self.assertEqual(kwargs["chat_id"], self.CHAT_ID)
        self.assertEqual(kwargs["text"], "⏰ позвонить в банк")
        # A repeating reminder carries its own off switch.
        self.assertEqual(
            _buttons(kwargs["reply_markup"]), [("task_button_off:ru", f"TASK_OFF_{task.id}")]
        )
        self.assertEqual(bot.get_history(self.CHAT_ID, 10_000)[-1].content, "⏰ позвонить в банк")
        self.assertEqual(await runner.tick(), 0)

    async def test_a_one_off_reminder_has_no_off_button(self) -> None:
        from brainy_core.tasks import Schedule

        # Set two minutes ago for one minute ago: it is simply due.
        task = self.raw.add(
            self.CHAT_ID,
            "reminder",
            "вода",
            Schedule(repeat="once", at=time.time() - 60),
            "",
            "ru",
            now=time.time() - 120,
        )
        application = self._application()
        await bot._build_task_runner(application, self.tasks).tick()
        self.assertEqual(application.bot.sent[0][1]["text"], "⏰ вода")
        self.assertIsNone(application.bot.sent[0][1]["reply_markup"])
        self.assertIsNone(self.raw.get(task.id))

    async def test_the_off_button_pauses_that_reminder(self) -> None:
        task = self._add()
        context = self._context()
        query = await self._press(context, f"TASK_OFF_{task.id}")
        self.assertEqual(self.raw.get(task.id).status, "paused")
        self.assertEqual(query.answers[0]["text"], "task_turned_off:ru")
        self.assertEqual(query.edits, [])

    async def test_a_user_who_blocked_the_bot_gets_their_reminders_paused(self) -> None:
        task = await self._due(self._add())

        class _BlockedBot(_Bot):
            async def send_message(self, *args: object, **kwargs: object) -> object:
                raise _ForbiddenError("bot was blocked by the user")

        application = self._application(bot_instance=_BlockedBot())
        self.assertEqual(await bot._build_task_runner(application, self.tasks).tick(), 0)
        paused = self.raw.get(task.id)
        self.assertEqual((paused.status, paused.pause_reason), ("paused", "blocked"))

    async def test_a_reminder_is_not_sent_once_the_access_has_run_out(self) -> None:
        import tempfile

        from brainy_core.access import AccessStore

        task = await self._due(self._add())
        with tempfile.TemporaryDirectory() as tmp:
            store = AccessStore(f"{tmp}/access.sqlite3")
            try:
                application = self._application(access=_AccessStoreStub(store))
                runner = bot._build_task_runner(application, self.tasks)
                self.assertEqual(await runner.tick(), 0)
                self.assertEqual(application.bot.sent, [])
                self.assertEqual(self.raw.get(task.id).pause_reason, "access")

                # A new code brings the reminders back.
                (code,) = store.create_codes(30)
                context = self._context(access=_AccessStoreStub(store))
                await bot._redeem_code(self._update(_TextMessage(code)), context, code, "ru")
                self.assertEqual(self.raw.get(task.id).status, "active")
            finally:
                store.close()

    async def test_the_reminder_goes_out_in_the_language_it_was_set_in(self) -> None:
        from brainy_core.tasks import Schedule

        task = self.raw.add(
            self.CHAT_ID,
            "reminder",
            "water",
            Schedule(repeat="daily", hour=9),
            "UTC",
            "en",
            now=time.time(),
        )
        await self._due(task)
        application = self._application()
        await bot._build_task_runner(application, self.tasks).tick()
        self.assertEqual(
            _buttons(application.bot.sent[0][1]["reply_markup"])[0][0], "task_button_off:en"
        )


class _RequestProvider:
    """A plain provider for scheduled requests: records each request, answers once."""

    supports_tools = True

    def __init__(self, text: str = "**Итог**: рынок вырос.", finish: str = "stop") -> None:
        self.text = text
        self.finish = finish
        self.requests: list[object] = []

    @property
    def model(self) -> ProviderModel:
        return ProviderModel(provider="fake", name="sched-model", is_local=False)

    async def chat(self, request: object) -> ChatResult:
        self.requests.append(request)
        if request.tools and not any(message.role == "tool" for message in request.messages):
            return ChatResult(
                text="",
                model=self.model,
                latency_ms=10,
                tool_calls=(ToolCall(id="c1", name="schedule_task", arguments=self.arguments),),
            )
        return ChatResult(
            text=self.text, model=self.model, latency_ms=10, finish_reason=self.finish
        )


class ScheduledRequestTests(unittest.IsolatedAsyncioTestCase):
    """Release 2: a request the model carries out on a schedule."""

    CHAT_ID = 7200

    def setUp(self) -> None:
        import tempfile

        from brainy_core.tasks import AsyncTaskStore, TaskStore

        self.tmp = tempfile.TemporaryDirectory()
        self.raw = TaskStore(f"{self.tmp.name}/tasks.sqlite3")
        self.tasks = AsyncTaskStore(self.raw)
        bot.clear(self.CHAT_ID)
        self.addCleanup(bot.clear, self.CHAT_ID)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.raw.close)

    def _application(self, provider=None, *, web_agent=None, bot_instance=None, settings=None):
        return SimpleNamespace(
            bot=bot_instance or _Bot(),
            bot_data={
                "translator": _Translator(),
                "access_store": None,
                "inference_provider": provider,
                "llm_semaphore": asyncio.Semaphore(1),
                "task_web_agent": web_agent,
                "settings_repo": settings,
            },
        )

    def _add(self, kind: str = "request", text: str = "сводка новостей о крипте", repeat="daily"):
        from brainy_core.tasks import Schedule

        schedule = (
            Schedule(repeat="daily", hour=8)
            if repeat == "daily"
            else Schedule(repeat="once", at=time.time() + 60)
        )
        task = self.raw.add(
            self.CHAT_ID, kind, text, schedule, "Europe/Berlin", "ru", now=time.time() - 120
        )
        self.raw._conn.execute(
            "UPDATE tasks SET next_run = ? WHERE id = ?", (time.time() - 1, task.id)
        )
        return self.raw.get(task.id)

    async def _run(self, application) -> list[str]:
        sent: list[tuple[object, str, dict]] = []

        async def capture(target, text: str, **kwargs: object) -> None:
            sent.append((target, text, kwargs))

        with patch.object(bot, "send_rich", capture):
            count = await bot._build_request_runner(application, self.tasks).tick()
        self.sent = sent
        return count

    async def test_a_due_request_is_answered_by_the_model_and_sent_to_its_chat(self) -> None:
        task = self._add()
        provider = _RequestProvider()
        application = self._application(provider)

        self.assertEqual(await self._run(application), 1)

        (request,) = provider.requests
        # No history, no tools: the request alone.
        self.assertEqual([m.role for m in request.messages], ["system", "user"])
        self.assertEqual(request.messages[1].content, "сводка новостей о крипте")
        self.assertEqual(request.tools, ())
        self.assertIn("scheduled earlier", request.messages[0].content)
        (target, text, kwargs) = self.sent[0]
        self.assertIn("сводка новостей о крипте", text)
        self.assertIn("рынок вырос", text)
        self.assertEqual(
            _buttons(kwargs["reply_markup"]), [("task_button_off:ru", f"TASK_OFF_{task.id}")]
        )
        # The reply goes to the task's chat and nowhere else.
        await target.effective_message.reply_text("x")
        self.assertEqual(application.bot.sent[-1][1]["chat_id"], self.CHAT_ID)
        history = bot.get_history(self.CHAT_ID, 10_000)
        self.assertIn("рынок вырос", history[-1].content)

    async def test_the_second_run_the_same_day_is_skipped_with_a_notice(self) -> None:
        provider = _RequestProvider()
        application = self._application(provider)
        first = self._add(kind="request_web")
        self.assertEqual(await self._run(application), 1)
        self.raw.delete(self.CHAT_ID, first.id)
        self._add(kind="request_web")
        self.assertEqual(await self._run(application), 0)
        self.assertEqual(len(provider.requests), 1)
        self.assertTrue(application.bot.sent[-1][1]["text"].startswith("task_skipped_limit:ru"))

    async def test_a_web_request_goes_through_the_scheduled_web_agent(self) -> None:
        from brainy_core.web_agent import AgentAnswer, WebSource

        calls: list[dict] = []

        class _Agent:
            async def run(self, query, language, **kwargs):
                calls.append({"query": query, **kwargs})
                return AgentAnswer(
                    text="Биткоин [тут](http://evil.example) вырос.",
                    model=ProviderModel(provider="fake", name="m", is_local=False),
                    sources=(WebSource("https://coindesk.com/a", "CoinDesk", True),),
                    searches=2,
                    pages_read=1,
                    steps=3,
                )

        self._add(kind="request_web")
        application = self._application(_RequestProvider(), web_agent=_Agent())
        self.assertEqual(await self._run(application), 1)
        self.assertEqual(calls[0]["query"], "сводка новостей о крипте")
        (_, text, kwargs) = self.sent[0]
        # Links come from the agent's own sources, never from the model's text.
        self.assertNotIn("evil.example", text)
        self.assertIn("(https://coindesk.com/a)", text)
        self.assertTrue(text.startswith("🌐"))

    async def test_every_search_failing_sends_nothing_and_retries(self) -> None:
        from brainy_core.web_agent import AgentAnswer

        class _Agent:
            async def run(self, query, language, **kwargs):
                return AgentAnswer(
                    text="Из памяти: ...",
                    model=ProviderModel(provider="fake", name="m", is_local=False),
                    sources=(),
                    searches=1,
                    pages_read=0,
                    steps=2,
                    search_errors=1,
                )

        task = self._add(kind="request_web")
        application = self._application(_RequestProvider(), web_agent=_Agent())
        self.assertEqual(await self._run(application), 0)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.get(task.id).fails, 1)

    async def test_an_empty_answer_is_a_failure_not_an_empty_message(self) -> None:
        task = self._add()
        application = self._application(_RequestProvider(text="<think>...</think>  "))
        self.assertEqual(await self._run(application), 0)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.get(task.id).fails, 1)

    async def test_a_cut_answer_says_so(self) -> None:
        self._add()
        application = self._application(_RequestProvider(finish="length"))
        await self._run(application)
        self.assertIn("answer_truncated:ru", self.sent[0][1])

    async def test_a_blocked_chat_pauses_its_tasks(self) -> None:
        task = self._add()
        application = self._application(_RequestProvider())

        async def forbidden(target, text: str, **kwargs: object) -> None:
            raise _ForbiddenError("blocked")

        with (
            patch.object(bot, "send_rich", forbidden),
            patch.object(bot, "_is_forbidden", lambda exc: isinstance(exc, _ForbiddenError)),
        ):
            await bot._build_request_runner(application, self.tasks).tick()
        self.assertEqual(self.raw.get(task.id).pause_reason, "blocked")

    async def test_the_chat_persona_is_used(self) -> None:
        self._add()

        class _Settings:
            async def get(self, chat_id):
                return SimpleNamespace(persona="bro")

        provider = _RequestProvider()
        await self._run(self._application(provider, settings=_Settings()))
        from brainy_core.persona import with_persona

        self.assertIn(with_persona("", "bro").strip(), provider.requests[0].messages[0].content)

    async def test_the_reminder_runner_leaves_requests_alone(self) -> None:
        self._add()
        application = self._application(_RequestProvider())
        self.assertEqual(await bot._build_task_runner(application, self.tasks).tick(), 0)
        self.assertEqual(application.bot.sent, [])

    async def test_the_request_runner_leaves_reminders_alone(self) -> None:
        reminder = self._add(kind="reminder", text="вода")
        application = self._application(_RequestProvider())
        self.assertEqual(await self._run(application), 0)
        self.assertEqual(self.raw.get(reminder.id).fails, 0)
        self.assertEqual(self.sent, [])

    async def test_the_card_limit_is_per_kind(self) -> None:
        # One web request held: a second is refused at the card, while a
        # request without the web and a reminder are still offered.
        self._add(kind="request_web")
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru", "task_tz": "Europe/Berlin"},
            application=SimpleNamespace(
                bot_data={"translator": _Translator(), "tasks_store": self.tasks}
            ),
        )
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=self.CHAT_ID))
        with patch.object(bot, "_has_full_access", lambda context: True):
            tool, _ = await bot._reminder_tool(update, context, "ru")
        from brainy_core.tool_agent import AgentArtifacts

        def call(arguments: dict):
            return tool.handler(arguments, AgentArtifacts(), None)

        web = await call(
            {"kind": "request", "web": True, "text": "x", "repeat": "daily", "time": "08:00"}
        )
        self.assertIn("with web search, the most allowed", web)
        plain = await call({"kind": "request", "text": "x", "repeat": "daily", "time": "08:00"})
        self.assertIn("Create and Cancel", plain)
        reminder = await call({"text": "вода", "in_minutes": 5})
        self.assertIn("Create and Cancel", reminder)

    async def test_the_tick_returns_at_once_and_runs_requests_in_the_background(self) -> None:
        release = asyncio.Event()
        started = asyncio.Event()

        class _Slow:
            async def tick(self):
                started.set()
                await release.wait()
                return 1

        slow = _Slow()
        context = SimpleNamespace(
            application=SimpleNamespace(bot_data={"task_runner": None, "request_runner": slow})
        )
        await asyncio.wait_for(bot._tasks_tick(context), 1)
        await asyncio.wait_for(started.wait(), 1)
        first = context.application.bot_data["request_run"]
        # A second tick while a request is generating starts nothing new.
        await bot._tasks_tick(context)
        self.assertIs(context.application.bot_data["request_run"], first)
        release.set()
        await first

    async def test_the_card_for_a_request_names_its_kind_and_the_web(self) -> None:
        provider = _RequestProvider()
        provider.arguments = (
            '{"kind": "request", "web": true, "text": "сводка новостей о крипте", '
            '"repeat": "daily", "time": "08:00"}'
        )
        context = SimpleNamespace(
            bot=_Bot(),
            chat_data={"language": "ru", "task_tz": "Europe/Berlin"},
            application=SimpleNamespace(
                bot_data={
                    "translator": _Translator(),
                    "llm_semaphore": asyncio.Semaphore(1),
                    "inference_provider": provider,
                    "image_tool_budget": None,
                    "tasks_store": self.tasks,
                    "access_store": None,
                }
            ),
            args=[],
        )
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=self.CHAT_ID),
            effective_user=SimpleNamespace(id=77, is_bot=False, language_code="ru"),
            message=_ImageMessage(),
            effective_message=_ImageMessage(),
            callback_query=None,
        )

        async def capture(update_arg, text: str, **kwargs: object) -> None:
            return None

        with patch.object(bot, "send_rich", capture):
            await bot.fast_reply_handler(update, context, "каждое утро в 8 сводку о крипте")
        (_, kwargs) = context.bot.sent[0]
        self.assertTrue(kwargs["text"].startswith("task_card_request:ru"))
        self.assertIn("task_request_web_note:ru", kwargs["text"])
        # Create stores it with its own kind.
        (create, _) = _buttons(kwargs["reply_markup"])
        query = _TaskQuery(create[1])
        update.callback_query = query
        await bot.button(update, context)
        (task,) = self.raw.list(self.CHAT_ID)
        self.assertEqual(task.kind, "request_web")
        self.assertTrue(query.edits[0].startswith("task_created_request:ru"))


class PageWatchRunTests(unittest.IsolatedAsyncioTestCase):
    """Release 3: a page read once a day, the model asked only when its text changed."""

    CHAT_ID = 7300
    URL = "https://shop.example.com/iphone-16"
    BEFORE = "Товар iPhone 16\nЦена: 79 990 ₽\n" + "Описание товара.\n" * 20
    AFTER = "Товар iPhone 16\nЦена: 74 990 ₽\n" + "Описание товара.\n" * 20

    def setUp(self) -> None:
        import tempfile

        from brainy_core.tasks import AsyncTaskStore, Schedule, TaskStore

        self.tmp = tempfile.TemporaryDirectory()
        self.raw = TaskStore(f"{self.tmp.name}/tasks.sqlite3")
        self.tasks = AsyncTaskStore(self.raw)
        bot.clear(self.CHAT_ID)
        self.addCleanup(bot.clear, self.CHAT_ID)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.raw.close)
        task = self.raw.add(
            self.CHAT_ID,
            "monitor",
            "цена iPhone 16",
            Schedule(repeat="daily", hour=9),
            "Europe/Berlin",
            "ru",
            now=time.time() - 120,
            url=self.URL,
            page=self.BEFORE,
        )
        self.task_id = task.id
        self.pages: list = []
        self.reads: list[str] = []

    def _due(self) -> None:
        self.raw._conn.execute(
            "UPDATE tasks SET next_run = ? WHERE id = ?", (time.time() - 1, self.task_id)
        )

    def _application(self, provider):
        return SimpleNamespace(
            bot=_Bot(),
            bot_data={
                "translator": _Translator(),
                "access_store": None,
                "inference_provider": provider,
                "llm_semaphore": asyncio.Semaphore(1),
                "task_web_agent": None,
                "settings_repo": None,
                "page_client": object(),
            },
        )

    async def _run(self, application, *pages) -> int:
        from brainy_core.page_watch import PageText

        queue = list(pages)
        sent: list = []

        async def fetch(session, url, retries=2, failure=None):
            self.reads.append(url)
            page = queue.pop(0)
            if isinstance(page, str) and page.startswith("FAIL:"):
                failure.append(page[5:])
                return None
            return page

        def extract(html):
            return PageText(html, False)

        async def capture(target, text: str, **kwargs: object) -> None:
            sent.append((target, text, kwargs))

        self._due()
        with (
            patch.object(bot, "fetch_page", fetch),
            patch.object(bot, "extract_text", extract),
            patch.object(bot, "send_rich", capture),
        ):
            count = await bot._build_request_runner(application, self.tasks).tick()
        self.sent = sent
        return count

    async def test_an_unchanged_page_costs_no_model_call_and_no_message(self) -> None:
        provider = _RequestProvider()
        application = self._application(provider)
        self.raw.page_failed(self.task_id, now=time.time())
        await self._run(application, self.BEFORE)
        # Read fine: the failure streak is over.
        self.assertEqual(self.raw.page(self.task_id).fails, 0)
        self.assertEqual(self.reads, [self.URL])
        self.assertEqual(provider.requests, [])
        self.assertEqual(self.sent, [])
        self.assertEqual(application.bot.sent, [])
        self.assertEqual(self.raw.get(self.task_id).status, "active")

    async def test_a_change_that_matters_is_sent_with_the_page_link(self) -> None:
        provider = _RequestProvider(
            "Цена снизилась: 79 990 ₽ → 74 990 ₽. [купить](http://evil.example)"
        )
        application = self._application(provider)
        self.assertEqual(await self._run(application, self.AFTER), 1)
        (request,) = provider.requests
        self.assertEqual(request.tools, ())
        user = request.messages[1].content
        self.assertIn("цена iPhone 16", user)
        self.assertIn("Цена: 79 990 ₽", user)
        self.assertIn("Цена: 74 990 ₽", user)
        # Only the changed lines go to the model, not the page.
        self.assertNotIn("Описание товара", user)
        ((target, text, kwargs),) = self.sent
        self.assertTrue(text.startswith("👁 цена iPhone 16"))
        self.assertIn("74 990", text)
        self.assertNotIn("evil.example", text)
        self.assertIn(f"]({self.URL})", text)
        self.assertEqual(
            _buttons(kwargs["reply_markup"]), [("task_button_off:ru", f"TASK_OFF_{self.task_id}")]
        )
        self.assertEqual(self.raw.page(self.task_id).text, self.AFTER)
        self.assertIn("74 990", bot.get_history(self.CHAT_ID, 10_000)[-1].content)

    async def test_a_change_the_model_calls_nothing_is_kept_quiet_but_becomes_the_baseline(
        self,
    ) -> None:
        provider = _RequestProvider("NOTHING")
        application = self._application(provider)
        await self._run(application, self.AFTER)
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.page(self.task_id).text, self.AFTER)
        self.assertEqual(list(bot.get_history(self.CHAT_ID, 10_000)), [])

    async def test_an_empty_answer_keeps_the_old_baseline_for_the_retry(self) -> None:
        provider = _RequestProvider("")
        await self._run(self._application(provider), self.AFTER)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.raw.page(self.task_id).text, self.BEFORE)
        self.assertEqual(self.raw.get(self.task_id).fails, 1)

    async def test_a_failed_send_keeps_the_old_baseline(self) -> None:
        provider = _RequestProvider("Цена снизилась.")
        application = self._application(provider)

        async def broken(*args, **kwargs):
            raise RuntimeError("telegram down")

        from brainy_core.page_watch import PageText

        async def fetch(session, url, retries=2, failure=None):
            return self.AFTER

        self._due()
        with (
            patch.object(bot, "fetch_page", fetch),
            patch.object(bot, "extract_text", lambda html: PageText(html, False)),
            patch.object(bot, "send_rich", broken),
        ):
            await bot._build_request_runner(application, self.tasks).tick()
        self.assertEqual(self.raw.page(self.task_id).text, self.BEFORE)

    async def test_an_unreadable_page_waits_two_days_then_pauses_with_a_notice(self) -> None:
        provider = _RequestProvider()
        application = self._application(provider)
        for day in range(1, 3):
            self.raw._conn.execute("DELETE FROM task_runs")
            await self._run(application, "FAIL:status 503")
            self.assertEqual(self.raw.page(self.task_id).fails, day)
            self.assertEqual(self.raw.get(self.task_id).status, "active")
            self.assertEqual(application.bot.sent, [])
        self.raw._conn.execute("DELETE FROM task_runs")
        await self._run(application, "FAIL:timeout")
        task = self.raw.get(self.task_id)
        self.assertEqual((task.status, task.pause_reason), ("paused", "error"))
        self.assertTrue(application.bot.sent[-1][1]["text"].startswith("task_monitor_gone:ru"))
        self.assertEqual(provider.requests, [])

    async def test_a_page_that_lost_its_text_counts_as_unreadable(self) -> None:
        provider = _RequestProvider()
        await self._run(self._application(provider), "Loading…")
        self.assertEqual(provider.requests, [])
        self.assertEqual(self.raw.page(self.task_id).fails, 1)
        self.assertEqual(self.raw.page(self.task_id).text, self.BEFORE)

    async def test_a_watch_without_a_stored_page_takes_this_one_as_its_baseline(self) -> None:
        self.raw._conn.execute("DELETE FROM task_pages")
        provider = _RequestProvider()
        await self._run(self._application(provider), self.AFTER)
        self.assertEqual(provider.requests, [])
        self.assertEqual(self.raw.page(self.task_id).text, self.AFTER)

    async def test_a_readable_page_clears_the_failure_count(self) -> None:
        self.raw.page_failed(self.task_id, now=time.time())
        await self._run(self._application(_RequestProvider()), self.BEFORE)
        self.assertEqual(self.raw.page(self.task_id).fails, 0)

    async def test_watches_and_requests_share_the_daily_runs(self) -> None:
        from brainy_core.tasks import Schedule

        provider = _RequestProvider("NOTHING")
        application = self._application(provider)
        other = self.raw.add(
            self.CHAT_ID,
            "request",
            "слово дня",
            Schedule(repeat="daily", hour=8),
            "Europe/Berlin",
            "ru",
            now=time.time() - 120,
        )
        self.raw._conn.execute(
            "UPDATE tasks SET next_run = ? WHERE id = ?", (time.time() - 2, other.id)
        )
        self.raw._conn.execute(
            "INSERT INTO task_runs (chat_id, kind, at) VALUES (?, 'request', ?)",
            (self.CHAT_ID, time.time() - 60),
        )
        await self._run(application, self.AFTER)
        # One run was left: the request took it, the watch was skipped.
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(self.reads, [])
        self.assertTrue(application.bot.sent[-1][1]["text"].startswith("task_skipped_limit:ru"))


class PageWatchFlowTests(unittest.IsolatedAsyncioTestCase):
    """A watch asked for in chat: the page is read through the bot's reader, the card shows,
    Create stores the task with its first reading, and /tasks counts it with requests."""

    CHAT_ID = 7400
    # The chat plumbing of the reminder tests, without running those tests again.
    setUp = ReminderTests.setUp
    _context = ReminderTests._context
    _update = ReminderTests._update
    _ask = ReminderTests._ask
    _press = ReminderTests._press

    PAGE = "Товар iPhone 16\nЦена: 79 990 ₽\n" + "Описание товара.\n" * 20

    async def _watch_card(self, context) -> str:
        from brainy_core.page_watch import PageText

        self.reads: list[str] = []

        async def fetch(session, url, retries=2, failure=None):
            self.reads.append(url)
            return self.PAGE

        context.application.bot_data["page_client"] = object()
        with (
            patch.object(bot, "fetch_page", fetch),
            patch.object(bot, "extract_text", lambda html: PageText(html, False)),
        ):
            await self._ask(context, "следи за ценой https://shop.example.com/iphone-16")
        (_, kwargs) = context.bot.sent[-1]
        self.assertTrue(kwargs["text"].startswith("task_card_monitor:ru"))
        (create, _) = _buttons(kwargs["reply_markup"])
        return create[1]

    def _provider(self):
        return _ReminderProvider(
            '{"kind": "monitor", "text": "цена iPhone 16", '
            '"url": "https://shop.example.com/iphone-16"}'
        )

    async def test_a_watch_is_read_then_created_with_its_first_reading(self) -> None:
        context = self._context(self._provider())
        create = await self._watch_card(context)
        self.assertEqual(self.reads, ["https://shop.example.com/iphone-16"])
        self.assertEqual(self.raw.list(self.CHAT_ID), [])

        query = await self._press(context, create)
        self.assertTrue(query.edits[0].startswith("task_created_monitor:ru"))
        (task,) = self.raw.list(self.CHAT_ID)
        self.assertEqual((task.kind, task.url), ("monitor", "https://shop.example.com/iphone-16"))
        self.assertEqual(self.raw.page(task.id).text, self.PAGE)

    async def test_without_a_page_session_the_model_hears_watching_is_off(self) -> None:
        provider = self._provider()
        context = self._context(provider)
        await self._ask(context, "следи за ценой https://shop.example.com/iphone-16")
        self.assertEqual(context.bot.sent, [])
        tool_results = [m.content for m in provider.requests[-1].messages if m.role == "tool"]
        self.assertIn("not available", tool_results[0])

    async def test_tasks_counts_watches_with_requests(self) -> None:
        from brainy_core.tasks import Schedule

        seen: list[dict] = []

        class _Kw(_Translator):
            def get_string(self, key: str, lang: str, **kwargs: object) -> str:
                if key == "task_list_title":
                    seen.append(kwargs)
                return super().get_string(key, lang, **kwargs)

        for kind, text in (("monitor", "цена"), ("request", "слово дня")):
            self.raw.add(
                self.CHAT_ID,
                kind,
                text,
                Schedule(repeat="daily", hour=9),
                "Europe/Berlin",
                "ru",
                now=time.time(),
                url="https://e.example.com/" if kind == "monitor" else "",
                page="x" if kind == "monitor" else None,
            )
        context = self._context()
        context.application.bot_data["translator"] = _Kw()
        await bot.tasks_command(self._update(), context)
        self.assertEqual((seen[-1]["requests"], seen[-1]["request_limit"]), (2, 2))
        self.assertIn("👁 цена", context.bot.sent[-1][1]["text"])


class PageWatchCardTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_card_names_the_site_and_warns_of_a_cut_page(self) -> None:
        from brainy_core.task_tool import TaskDraft
        from brainy_core.tasks import Schedule

        context = SimpleNamespace(
            application=SimpleNamespace(bot_data={"translator": _Translator()}), chat_data={}
        )
        draft = TaskDraft(
            text="цена iPhone 16",
            schedule=Schedule(repeat="daily", hour=9),
            tz="Europe/Berlin",
            kind="monitor",
            url="https://www.shop.example.com/x?y=1",
            page="x",
            page_cut=True,
        )
        text = bot._task_card_text(context, "ru", "task_card", draft)
        self.assertTrue(text.startswith("task_card_monitor:ru"))
        self.assertIn("🔗 Shop.example.com", text)
        self.assertIn("task_monitor_note:ru", text)
        self.assertIn("task_monitor_cut:ru", text)


class MemoryChoiceWithRealStringsTests(unittest.IsolatedAsyncioTestCase):
    """Real translations: a label with a placeholder must be filled everywhere."""

    CHAT_ID = 4242

    async def test_picking_a_memory_step_confirms_and_redraws_in_every_language(self) -> None:
        from localization import Translator

        translator = Translator(str(Path(__file__).resolve().parents[1] / "translations.json"))
        for lang in translator.supported_languages:
            for budget in (0, 10_000, 50_000, 150_000):
                with self.subTest(lang=lang, budget=budget):
                    answers: list[dict] = []
                    edits: list[dict] = []
                    query = _CallbackQuery(f"{bot.ACTION_SET_MEMORY}_{budget}")

                    async def answer(_a=answers, **kwargs: object) -> None:
                        _a.append(kwargs)

                    async def edit(_e=edits, **kwargs: object) -> None:
                        _e.append(kwargs)

                    query.answer = answer
                    query.edit_message_text = edit
                    context = SimpleNamespace(
                        chat_data={"language": lang, "memory_budget": 10_000},
                        application=SimpleNamespace(
                            bot_data={"translator": translator, "settings_repo": None}
                        ),
                        bot=SimpleNamespace(),
                    )
                    update = SimpleNamespace(
                        callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
                    )
                    await bot.button(update, context)

                    self.assertEqual(context.chat_data["memory_budget"], budget)
                    self.assertNotIn("{", answers[-1]["text"])
                    self.assertTrue(edits, "the settings hub was not redrawn")


def _callback_data(keyboard) -> list[object]:
    """Callback data of every button, with real or stubbed telegram classes."""

    rows = getattr(keyboard, "inline_keyboard", None)
    if rows is None:  # the stub: InlineKeyboardMarkup(rows)
        rows = keyboard.args[0]
    return [
        getattr(button, "callback_data", None) or button.__dict__.get("callback_data")
        for row in rows
        for button in row
    ]


class FeedbackForwardingTests(unittest.IsolatedAsyncioTestCase):
    """/feedback: the user's words reach the owner's chats, and nowhere else."""

    CHAT_ID = 5151
    OWNER = 215324216
    CHANNEL = -1002402157873

    def setUp(self) -> None:
        for registry in (bot.user_message_buffers, bot.user_last_update, bot.user_job_trackers):
            registry.pop(self.CHAT_ID, None)

    tearDown = setUp

    def _context(self, *, targets=(OWNER, CHANNEL), chat_data=None, fail_to=()):
        telegram_bot = _Bot()
        original = telegram_bot.send_message

        async def send_message(*args, **kwargs):
            if kwargs.get("chat_id") in fail_to:
                raise RuntimeError("chat not found")
            return await original(*args, **kwargs)

        telegram_bot.send_message = send_message
        return SimpleNamespace(
            bot=telegram_bot,
            chat_data={"language": "ru"} if chat_data is None else chat_data,
            job_queue=_JobQueue(),
            args=[],
            application=SimpleNamespace(
                bot_data={"translator": _Translator(), "feedback_chat_ids": tuple(targets)}
            ),
        )

    def _update(self, text: str):
        message = _TextMessage(text)
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=self.CHAT_ID),
            effective_user=SimpleNamespace(
                id=self.CHAT_ID, first_name="Анна", last_name=None, username="anna", is_bot=False
            ),
            message=message,
            edited_message=None,
            effective_message=message,
        )

    def _sent_to(self, context, chat_id):
        return [kw["text"] for _, kw in context.bot.sent if kw.get("chat_id") == chat_id]

    async def test_feedback_after_the_command_goes_to_every_owner_chat_verbatim(self) -> None:
        context = self._context()
        await bot.feedback_command(self._update("/feedback бот\nне понял <b>вопрос</b>"), context)

        for target in (self.OWNER, self.CHANNEL):
            (text,) = self._sent_to(context, target)
            self.assertIn("бот\nне понял <b>вопрос</b>", text)
            self.assertIn("@anna", text)
            self.assertIn(f"id {self.CHAT_ID}", text)
        self.assertEqual(self._sent_to(context, self.CHAT_ID), ["feedback_sent:ru"])
        # Plain text: the user's markup is never interpreted.
        self.assertTrue(all("parse_mode" not in kw for _, kw in context.bot.sent))

    async def test_a_bare_command_asks_and_the_reply_is_forwarded_not_answered(self) -> None:
        context = self._context()
        await bot.feedback_command(self._update("/feedback"), context)
        self.assertEqual(self._sent_to(context, self.CHAT_ID), ["feedback_prompt:ru"])

        await bot.handle_message(self._update("картинки рисует медленно"), context)

        self.assertIn("картинки рисует медленно", self._sent_to(context, self.OWNER)[0])
        self.assertNotIn(self.CHAT_ID, bot.user_message_buffers)
        self.assertEqual(context.job_queue.calls, [])
        # The prompt is spent: the next message is an ordinary question again.
        await bot.handle_message(self._update("а сколько будет 2+2?"), context)
        self.assertEqual(bot.user_message_buffers[self.CHAT_ID], ["а сколько будет 2+2?"])
        self.assertEqual(len(self._sent_to(context, self.OWNER)), 1)

    async def test_the_settings_button_asks_for_feedback(self) -> None:
        context = self._context()
        query = _CallbackQuery(bot.ACTION_WRITE_FEEDBACK)
        update = SimpleNamespace(
            callback_query=query, effective_chat=SimpleNamespace(id=self.CHAT_ID)
        )
        await bot.button(update, context)

        self.assertEqual(self._sent_to(context, self.CHAT_ID), ["feedback_prompt:ru"])
        self.assertTrue(bot._awaiting_feedback(context))

    async def test_an_old_prompt_does_not_swallow_a_question(self) -> None:
        context = self._context(chat_data={"language": "ru", "awaiting_feedback": 1.0})
        await bot.handle_message(self._update("что такое фотосинтез?"), context)

        self.assertEqual(self._sent_to(context, self.OWNER), [])
        self.assertEqual(bot.user_message_buffers[self.CHAT_ID], ["что такое фотосинтез?"])

    async def test_one_unreachable_owner_chat_does_not_lose_the_feedback(self) -> None:
        # The first owner chat fails: the second one must still get it.
        context = self._context(targets=(self.CHANNEL, self.OWNER), fail_to=(self.CHANNEL,))
        await bot.feedback_command(self._update("/feedback всё ок"), context)

        self.assertEqual(len(self._sent_to(context, self.OWNER)), 1)
        self.assertEqual(self._sent_to(context, self.CHAT_ID), ["feedback_sent:ru"])

    async def test_the_user_is_told_when_nothing_was_delivered(self) -> None:
        context = self._context(fail_to=(self.OWNER, self.CHANNEL))
        await bot.feedback_command(self._update("/feedback всё ок"), context)

        self.assertEqual(self._sent_to(context, self.CHAT_ID), ["feedback_failed:ru"])

    async def test_a_chat_cannot_flood_the_owner(self) -> None:
        context = self._context(targets=(self.OWNER,))
        for index in range(bot._FEEDBACK_PER_HOUR + 3):
            await bot.feedback_command(self._update(f"/feedback отзыв {index}"), context)

        self.assertEqual(len(self._sent_to(context, self.OWNER)), bot._FEEDBACK_PER_HOUR)
        self.assertEqual(self._sent_to(context, self.CHAT_ID)[-1], "feedback_too_many:ru")

    async def test_a_long_text_is_cut_not_dropped(self) -> None:
        context = self._context(targets=(self.OWNER,))
        await bot.feedback_command(self._update("/feedback " + "я" * 10_000), context)

        (text,) = self._sent_to(context, self.OWNER)
        self.assertLess(len(text), 4096)  # Telegram's message limit
        self.assertTrue(text.endswith("…"))

    async def test_without_owner_chats_there_is_no_feedback_at_all(self) -> None:
        context = self._context(targets=())
        context.chat_data["awaiting_feedback"] = 9e18
        self.assertFalse(bot._awaiting_feedback(context))
        keyboard = bot.get_settings_keyboard(context, "ru")
        self.assertNotIn(
            bot.ACTION_WRITE_FEEDBACK,
            _callback_data(keyboard),
        )

    async def test_the_settings_hub_offers_feedback_when_it_is_on(self) -> None:
        context = self._context()
        keyboard = bot.get_settings_keyboard(context, "ru")
        self.assertIn(
            bot.ACTION_WRITE_FEEDBACK,
            _callback_data(keyboard),
        )


class CodeFileNameTests(unittest.TestCase):
    def test_unnamed_code_blocks_get_a_plain_name(self) -> None:
        self.assertEqual(bot._code_file_name("readable.py"), "script.py")
        self.assertEqual(bot._code_file_name("readable.txt"), "code.txt")
        self.assertEqual(bot._code_file_name("top_files.py"), "top_files.py")
        self.assertEqual(bot._code_file_name(None), "code.txt")


class TelegramTransportTests(unittest.IsolatedAsyncioTestCase):
    def test_a_failed_connect_is_retried_by_the_transport(self) -> None:
        captured: dict[str, object] = {}

        class _Request:
            def __init__(self, **kwargs: object) -> None:
                captured.update(kwargs)

        fake = types.ModuleType("telegram.request")
        fake.HTTPXRequest = _Request
        with patch.dict(sys.modules, {"telegram.request": fake}):
            bot._telegram_request()

        transport = captured["httpx_kwargs"]["transport"]
        self.assertEqual(transport._pool._retries, bot._TELEGRAM_CONNECT_RETRIES)
        self.assertGreaterEqual(bot._TELEGRAM_CONNECT_RETRIES, 1)
        self.assertEqual(captured["connect_timeout"], 15)

    async def test_an_unhandled_error_is_logged_without_the_text(self) -> None:
        update = SimpleNamespace(
            effective_chat=SimpleNamespace(id=777),
            message=SimpleNamespace(text="секретный текст пользователя"),
        )
        context = SimpleNamespace(error=RuntimeError("boom"))
        with self.assertLogs(bot.logger, level="ERROR") as logs:
            await bot._log_unhandled_error(update, context)
        line = logs.records[0].getMessage()
        self.assertIn("type=RuntimeError", line)
        self.assertIn("chat=777", line)
        self.assertNotIn("секретный", "\n".join(logs.output))
