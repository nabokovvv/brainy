from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import textwrap
import time
import unittest

from pathlib import Path

import httpx

from brainy_core.voice import (
    CloudTranscriber,
    RumbleTranscriber,
    WhisperCppTranscriber,
    WhisperTranscriber,
    WhisperTranscriptionError,
)


class FakeWhisperModel:
    def __init__(self, text: str = "  voice text  ") -> None:
        self.text = text
        self.calls: list[tuple[str, dict[str, object]]] = []

    def transcribe(self, audio_path: str, **options: object) -> dict[str, str]:
        self.calls.append((audio_path, options))
        return {"text": self.text}


class ConcurrencyTrackingModel(FakeWhisperModel):
    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, audio_path: str, **options: object) -> dict[str, str]:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.02)
            return super().transcribe(audio_path, **options)
        finally:
            with self._lock:
                self.active -= 1


class BlockingWhisperModel(ConcurrencyTrackingModel):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def transcribe(self, audio_path: str, **options: object) -> dict[str, str]:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if not self.release.wait(timeout=2):
                raise TimeoutError("test did not release transcription")
            return FakeWhisperModel.transcribe(self, audio_path, **options)
        finally:
            with self._lock:
                self.active -= 1


class BlockingLoader:
    def __init__(self, model: FakeWhisperModel) -> None:
        self.model = model
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, model_name: str) -> FakeWhisperModel:
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.entered.set()
        try:
            if not self.release.wait(timeout=2):
                raise TimeoutError("test did not release model load")
            return self.model
        finally:
            with self._lock:
                self.active -= 1


class WhisperTranscriberTests(unittest.IsolatedAsyncioTestCase):
    def test_global_asyncio_shutdown_does_not_hang_on_transcription(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import threading
            import time

            from brainy_core.voice import WhisperTranscriber


            class Model:
                def __init__(self):
                    self.entered = threading.Event()

                def transcribe(self, audio_path, **options):
                    self.entered.set()
                    time.sleep(0.05)
                    return {"text": "done"}


            async def main():
                model = Model()
                transcriber = WhisperTranscriber("base", loader=lambda _: model)
                asyncio.create_task(transcriber.transcribe("voice.oga", language="en"))
                while not model.entered.is_set():
                    await asyncio.sleep(0)


            asyncio.run(main())
            print("shutdown-complete")
            """
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("shutdown-complete", result.stdout)

    async def test_preserves_existing_transcription_options_and_reuses_model(self) -> None:
        model = FakeWhisperModel()
        loads: list[str] = []

        def loader(model_name: str) -> FakeWhisperModel:
            loads.append(model_name)
            return model

        transcriber = WhisperTranscriber("base", loader=loader)

        first, second = await asyncio.gather(
            transcriber.transcribe("first.oga", language="ru"),
            transcriber.transcribe("second.oga", language="ru"),
        )

        self.assertEqual((first, second), ("voice text", "voice text"))
        self.assertEqual(loads, ["base"])
        self.assertTrue(transcriber.is_loaded)
        self.assertEqual(model.calls[0][1]["beam_size"], 3)
        self.assertEqual(model.calls[0][1]["temperature"], 0.0)
        self.assertTrue(model.calls[0][1]["condition_on_previous_text"])

    async def test_empty_transcription_is_a_safe_error(self) -> None:
        transcriber = WhisperTranscriber("base", loader=lambda _: FakeWhisperModel("  "))

        with self.assertRaises(WhisperTranscriptionError):
            await transcriber.transcribe("voice.oga", language="en")

    async def test_transcriptions_are_serialized_for_local_resource_safety(self) -> None:
        model = ConcurrencyTrackingModel()
        transcriber = WhisperTranscriber("base", loader=lambda _: model)

        await asyncio.gather(
            transcriber.transcribe("first.oga", language="en"),
            transcriber.transcribe("second.oga", language="en"),
        )

        self.assertEqual(model.max_active, 1)

    async def test_cancel_waits_for_thread_before_next_transcription(self) -> None:
        model = BlockingWhisperModel()
        transcriber = WhisperTranscriber("base", loader=lambda _: model)

        first = asyncio.create_task(transcriber.transcribe("first.oga", language="en"))
        entered = await asyncio.to_thread(model.entered.wait, 1)
        self.assertTrue(entered)
        first.cancel()
        second = asyncio.create_task(transcriber.transcribe("second.oga", language="en"))
        await asyncio.sleep(0.02)

        self.assertEqual(model.max_active, 1)
        model.release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertEqual(results[1], "voice text")
        self.assertEqual(model.max_active, 1)

    async def test_cancelled_prefetch_remains_single_flight(self) -> None:
        loader = BlockingLoader(FakeWhisperModel())
        transcriber = WhisperTranscriber("base", loader=loader)

        first = asyncio.create_task(transcriber.prefetch())
        entered = await asyncio.to_thread(loader.entered.wait, 1)
        self.assertTrue(entered)
        first.cancel()
        second = asyncio.create_task(transcriber.prefetch())
        await asyncio.sleep(0.02)

        self.assertEqual(loader.calls, 1)
        self.assertEqual(loader.max_active, 1)
        loader.release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

        self.assertIsInstance(results[0], asyncio.CancelledError)
        self.assertIsNone(results[1])
        self.assertEqual(loader.calls, 1)
        self.assertTrue(transcriber.is_loaded)


class FakeProcess:
    def __init__(self, stdout: bytes = b"  voice text  ", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.terminated = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self.stdout, b"ignored diagnostics"

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    async def wait(self) -> int:
        return self.returncode


class WhisperCppTranscriberTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_configured_model_and_returns_text(self) -> None:
        calls: list[tuple[object, ...]] = []
        processes = [FakeProcess(stdout=b""), FakeProcess()]

        async def factory(*args: object, **kwargs: object) -> FakeProcess:
            calls.append(args)
            self.assertIn("stdout", kwargs)
            return processes.pop(0)

        transcriber = WhisperCppTranscriber(
            executable="~/bin/whisper-cli",
            model_path="~/models/large-v3.bin",
            process_factory=factory,
        )

        text = await transcriber.transcribe("voice.oga", language="ru")

        self.assertEqual(text, "voice text")
        self.assertIn("voice.oga", calls[0])
        self.assertIn("pcm_s16le", calls[0])
        self.assertIn("ru", calls[1])
        self.assertTrue(any(str(argument).endswith(".wav") for argument in calls[1]))

    async def test_nonzero_exit_is_a_safe_error(self) -> None:
        calls = 0

        async def factory(*_: object, **__: object) -> FakeProcess:
            nonlocal calls
            calls += 1
            return FakeProcess(
                stdout=b"" if calls == 1 else b"failure", returncode=0 if calls == 1 else 1
            )

        transcriber = WhisperCppTranscriber(
            executable="whisper-cli",
            model_path="large-v3.bin",
            process_factory=factory,
        )

        with self.assertRaisesRegex(WhisperTranscriptionError, "failed"):
            await transcriber.transcribe("voice.oga", language="en")


class _RumbleProcess:
    def __init__(self, returncode: int = 0) -> None:
        self.returncode = returncode

    async def wait(self) -> int:
        return self.returncode


class _FallbackTranscriber:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def transcribe(self, audio_path: str, *, language: str) -> str:
        self.calls.append((audio_path, language))
        return "fallback text"


class RumbleTranscriberTests(unittest.IsolatedAsyncioTestCase):
    async def test_runs_script_with_language_and_returns_output_file_text(self) -> None:
        calls: list[tuple[object, ...]] = []

        async def factory(*args: object, **_: object) -> _RumbleProcess:
            calls.append(args)
            Path(str(args[3])).write_text("  rumble text  \n", encoding="utf-8")
            return _RumbleProcess()

        fallback = _FallbackTranscriber()
        transcriber = RumbleTranscriber(
            python_executable="py", script_path="t.py", fallback=fallback, process_factory=factory
        )

        text = await transcriber.transcribe("voice.oga", language="ru")

        self.assertEqual(text, "rumble text")
        self.assertEqual(calls[0][:3], ("py", "t.py", "voice.oga"))
        self.assertEqual(calls[0][4:], ("ru", "--no-fallback"))
        self.assertFalse(Path(str(calls[0][3])).exists())
        self.assertEqual(fallback.calls, [])

    async def test_failure_or_empty_output_uses_fallback(self) -> None:
        for returncode in (1, 0):

            async def factory(
                *_: object, returncode: int = returncode, **__: object
            ) -> _RumbleProcess:
                return _RumbleProcess(returncode)

            fallback = _FallbackTranscriber()
            transcriber = RumbleTranscriber(
                python_executable="py",
                script_path="t.py",
                fallback=fallback,
                process_factory=factory,
            )

            self.assertEqual(await transcriber.transcribe("v.oga", language="en"), "fallback text")
            self.assertEqual(fallback.calls, [("v.oga", "en")])

    async def test_failure_without_fallback_is_a_safe_error(self) -> None:
        async def factory(*_: object, **__: object) -> _RumbleProcess:
            return _RumbleProcess(2)

        transcriber = RumbleTranscriber(
            python_executable="py", script_path="t.py", process_factory=factory
        )

        with self.assertRaisesRegex(WhisperTranscriptionError, "Rumble"):
            await transcriber.transcribe("v.oga", language="en")


class CloudTranscriberTests(unittest.IsolatedAsyncioTestCase):
    def _audio(self) -> str:
        directory = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        path = directory / "voice.oga"
        path.write_bytes(b"OggS-fake")
        return str(path)

    def _transcriber(self, handler, fallback=None) -> CloudTranscriber:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        return CloudTranscriber(
            base_url="http://gw/v1/",
            api_key="k",
            model="groq/whisper-large-v3-turbo",
            fallback=fallback,
            client=client,
        )

    async def test_posts_model_and_ogg_file_and_returns_text(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"text": "  привет  "})

        fallback = _FallbackTranscriber()
        text = await self._transcriber(handler, fallback).transcribe(self._audio(), language="ru")

        self.assertEqual(text, "привет")
        self.assertEqual(fallback.calls, [])
        request = seen[0]
        self.assertEqual(str(request.url), "http://gw/v1/audio/transcriptions")
        self.assertEqual(request.headers["authorization"], "Bearer k")
        body = request.read()
        self.assertIn(b"groq/whisper-large-v3-turbo", body)
        self.assertIn(b'filename="voice.ogg"', body)
        self.assertIn(b"OggS-fake", body)

    async def test_error_status_empty_text_or_bad_json_use_fallback(self) -> None:
        responses = [
            httpx.Response(503, json={"error": "down"}),
            httpx.Response(200, json={"text": "   "}),
            httpx.Response(200, content=b"not json"),
        ]
        for response in responses:
            fallback = _FallbackTranscriber()
            audio = self._audio()
            transcriber = self._transcriber(lambda _r, response=response: response, fallback)

            self.assertEqual(await transcriber.transcribe(audio, language="en"), "fallback text")
            self.assertEqual(fallback.calls, [(audio, "en")])

    async def test_unreachable_gateway_uses_fallback(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        fallback = _FallbackTranscriber()
        audio = self._audio()
        text = await self._transcriber(handler, fallback).transcribe(audio, language="ru")

        self.assertEqual(text, "fallback text")
        self.assertEqual(fallback.calls, [(audio, "ru")])

    async def test_failure_without_fallback_is_a_safe_error(self) -> None:
        transcriber = self._transcriber(lambda _r: httpx.Response(500))

        with self.assertRaisesRegex(WhisperTranscriptionError, "Cloud"):
            await transcriber.transcribe(self._audio(), language="en")


if __name__ == "__main__":
    unittest.main()
