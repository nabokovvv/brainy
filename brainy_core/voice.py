"""Lazy, dependency-injected Whisper transcription service."""

from __future__ import annotations

import asyncio
import tempfile
from functools import partial
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx


class WhisperModel(Protocol):
    def transcribe(self, audio_path: str, **options: Any) -> dict[str, Any]: ...


class WhisperTranscriptionError(RuntimeError):
    """Safe error raised when Whisper returns an unusable transcription."""


class WhisperCppTranscriber:
    """Run the owner's whisper.cpp model on demand and release it after each voice note."""

    def __init__(
        self,
        *,
        executable: str | Path,
        model_path: str | Path,
        ffmpeg_executable: str | Path = "/opt/homebrew/bin/ffmpeg",
        process_factory: Callable[..., Any] = asyncio.create_subprocess_exec,
    ) -> None:
        if not all(str(value).strip() for value in (executable, model_path, ffmpeg_executable)):
            raise ValueError("whisper.cpp executable, model, and FFmpeg paths must be non-empty.")
        self._executable = str(Path(executable).expanduser())
        self._model_path = str(Path(model_path).expanduser())
        self._ffmpeg_executable = str(Path(ffmpeg_executable).expanduser())
        self._process_factory = process_factory
        self._transcribe_lock = asyncio.Lock()

    async def transcribe(self, audio_path: str | Path, *, language: str) -> str:
        path = str(audio_path)
        if not path or not language.strip():
            raise ValueError("Audio path and language must be non-empty.")
        async with self._transcribe_lock:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                wav_path = Path(temporary.name)
            try:
                await self._run_process(
                    self._ffmpeg_executable,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    path,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                    timeout=30,
                    error_message="Voice conversion failed.",
                )
                stdout = await self._run_process(
                    self._executable,
                    "-m",
                    self._model_path,
                    "-f",
                    str(wav_path),
                    "-l",
                    language,
                    "-np",
                    "-nt",
                    "-bo",
                    "3",
                    "-bs",
                    "3",
                    timeout=120,
                    error_message="whisper.cpp transcription failed.",
                )
            finally:
                wav_path.unlink(missing_ok=True)
        text = stdout.decode("utf-8", errors="replace").strip()
        if not text:
            raise WhisperTranscriptionError("whisper.cpp returned an empty transcription.")
        return text

    async def _run_process(
        self,
        *args: str,
        timeout: float,
        error_message: str,
    ) -> bytes:
        process = await self._process_factory(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.CancelledError:
            await self._stop_process(process)
            raise
        except TimeoutError as exc:
            await self._stop_process(process)
            raise WhisperTranscriptionError(error_message) from exc
        if process.returncode != 0:
            raise WhisperTranscriptionError(error_message)
        return stdout

    @staticmethod
    async def _stop_process(process: Any) -> None:
        if process.returncode is not None:
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except TimeoutError:
            process.kill()
            await asyncio.wait_for(process.wait(), timeout=5)


class CloudTranscriber:
    """Send a voice note to an OpenAI-compatible transcription endpoint (OmniRoute).

    Any transport error, non-200 answer or empty text hands the note to the local
    fallback, so the cloud being down never costs the user their voice message.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        fallback: Any | None = None,
        timeout: float = 30,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not all(str(value).strip() for value in (base_url, api_key, model)):
            raise ValueError("Cloud STT base URL, key and model must be non-empty.")
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._api_key = api_key
        self._model = model
        self._fallback = fallback
        self._timeout = timeout
        self._client = client

    async def transcribe(self, audio_path: str | Path, *, language: str) -> str:
        path = str(audio_path)
        if not path or not language.strip():
            raise ValueError("Audio path and language must be non-empty.")
        try:
            return await self._run_cloud(path)
        except WhisperTranscriptionError:
            if self._fallback is None:
                raise
            return await self._fallback.transcribe(path, language=language)

    async def _run_cloud(self, path: str) -> str:
        # The speech language is detected by the model: the chat UI language says
        # nothing about what the user speaks. Telegram's ``.oga`` suffix is rejected
        # by Whisper backends, so the upload is named ``.ogg`` (same Opus container).
        audio = await asyncio.to_thread(Path(path).read_bytes)
        client = self._client or httpx.AsyncClient()
        try:
            response = await client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                data={"model": self._model},
                files={"file": ("voice.ogg", audio, "audio/ogg")},
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise WhisperTranscriptionError("Cloud transcription is unreachable.") from exc
        finally:
            if self._client is None:
                await client.aclose()
        if response.status_code != 200:
            raise WhisperTranscriptionError("Cloud transcription failed.")
        try:
            text = str(response.json().get("text") or "").strip()
        except (ValueError, AttributeError) as exc:
            raise WhisperTranscriptionError("Cloud transcription returned no text.") from exc
        if not text:
            raise WhisperTranscriptionError("Cloud transcription returned an empty text.")
        return text


class RumbleTranscriber:
    """Run the local Rumble-2-Flash script per voice note; fall back to another transcriber.

    The script loads the model on the Apple GPU, writes the transcript, and exits, so no
    model stays resident between voice notes.
    """

    def __init__(
        self,
        *,
        python_executable: str | Path,
        script_path: str | Path,
        fallback: Any | None = None,
        timeout: float = 120,
        process_factory: Callable[..., Any] = asyncio.create_subprocess_exec,
    ) -> None:
        if not all(str(value).strip() for value in (python_executable, script_path)):
            raise ValueError("Rumble python and script paths must be non-empty.")
        self._python = str(Path(python_executable).expanduser())
        self._script = str(Path(script_path).expanduser())
        self._fallback = fallback
        self._timeout = timeout
        self._process_factory = process_factory
        self._transcribe_lock = asyncio.Lock()

    async def transcribe(self, audio_path: str | Path, *, language: str) -> str:
        path = str(audio_path)
        if not path or not language.strip():
            raise ValueError("Audio path and language must be non-empty.")
        try:
            async with self._transcribe_lock:
                return await self._run_rumble(path, language)
        except WhisperTranscriptionError:
            if self._fallback is None:
                raise
            return await self._fallback.transcribe(path, language=language)

    async def _run_rumble(self, path: str, language: str) -> str:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temporary:
            output_path = Path(temporary.name)
        try:
            process = await self._process_factory(
                self._python,
                self._script,
                path,
                str(output_path),
                language,
                "--no-fallback",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=self._timeout)
            except asyncio.CancelledError:
                await WhisperCppTranscriber._stop_process(process)
                raise
            except TimeoutError as exc:
                await WhisperCppTranscriber._stop_process(process)
                raise WhisperTranscriptionError("Rumble transcription timed out.") from exc
            if process.returncode != 0:
                raise WhisperTranscriptionError("Rumble transcription failed.")
            text = output_path.read_text(encoding="utf-8", errors="replace").strip()
        finally:
            output_path.unlink(missing_ok=True)
        if not text:
            raise WhisperTranscriptionError("Rumble returned an empty transcription.")
        return text


def _load_whisper_model(model_name: str) -> WhisperModel:
    import torch
    import whisper

    torch.set_num_threads(4)
    return whisper.load_model(model_name)


async def _run_blocking_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Delay cancellation until the underlying thread has actually stopped using inputs."""

    loop = asyncio.get_running_loop()
    thread_future = loop.run_in_executor(None, partial(function, *args, **kwargs))
    cancellation_requested = False
    while True:
        try:
            result = await asyncio.shield(thread_future)
            break
        except asyncio.CancelledError:
            cancellation_requested = True
        except Exception:
            if cancellation_requested:
                raise asyncio.CancelledError() from None
            raise

    if cancellation_requested:
        raise asyncio.CancelledError()
    return result


class WhisperTranscriber:
    """Load Whisper once, on the first voice message, and reuse it safely."""

    def __init__(
        self,
        model_name: str = "base",
        *,
        loader: Callable[[str], WhisperModel] = _load_whisper_model,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Whisper model name must be non-empty.")
        self._model_name = model_name
        self._loader = loader
        self._model: WhisperModel | None = None
        self._load_lock = asyncio.Lock()
        self._transcribe_lock = asyncio.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def prefetch(self) -> None:
        await self._get_model()

    async def transcribe(self, audio_path: str | Path, *, language: str) -> str:
        path = str(audio_path)
        if not path:
            raise ValueError("Audio path must be non-empty.")
        model = await self._get_model()
        async with self._transcribe_lock:
            result = await _run_blocking_call(
                model.transcribe,
                path,
                language=language,
                beam_size=3,
                temperature=0.0,
                condition_on_previous_text=True,
            )
        text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise WhisperTranscriptionError("Whisper returned an empty transcription.")
        return text.strip()

    async def _get_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                await _run_blocking_call(self._load_and_store_model)
        return self._model

    def _load_and_store_model(self) -> WhisperModel:
        model = self._loader(self._model_name)
        self._model = model
        return model
