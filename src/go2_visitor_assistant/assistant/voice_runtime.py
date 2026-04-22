from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
import numpy as np
from openai import AsyncOpenAI, OpenAI
import sounddevice as sd

from ..config import AssistantSettings, load_settings
from ..domain.models import AssistantSession, SessionPhase
from ..tools.navigation import NavigationRuntime
from ..tools.recognition_runtime import RecognitionRuntime
from ..tools.registry import DestinationCatalog, VisitorRegistry
from .runtime import ReceptionAgentRuntime

VOICE_LAYER_PROMPT = (
    "You are the voice transport layer for a robot assistant. "
    "Do not answer user questions yourself. "
    "Only transcribe user speech and route the text to the application."
)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return bool(default)
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _extract_last_new_ai_message(
    messages: list[BaseMessage],
    already_printed: int,
) -> tuple[str, int]:
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    new_messages = ai_messages[already_printed:]
    last_text = ""
    for message in new_messages:
        text = _message_text(message).strip()
        if text:
            last_text = text
    return last_text, len(ai_messages)


def _is_connection_closed_exc(exc: BaseException) -> bool:
    name = exc.__class__.__name__.lower()
    if "connectionclosed" in name:
        return True
    text = str(exc).lower()
    return "keepalive ping timeout" in text or "no close frame received" in text


def _startup_checks(settings: AssistantSettings) -> None:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required.")
    if not settings.gallery_path.is_file():
        raise FileNotFoundError(f"gallery_not_found:{settings.gallery_path}")
    if not settings.gallery_metadata_path.is_file():
        raise FileNotFoundError(f"gallery_metadata_not_found:{settings.gallery_metadata_path}")
    if not settings.visitor_registry_path.is_file():
        raise FileNotFoundError(f"visitor_registry_not_found:{settings.visitor_registry_path}")
    if not settings.nav_destinations_path.is_file():
        raise FileNotFoundError(f"nav_destinations_not_found:{settings.nav_destinations_path}")


@dataclass
class _SpeakerConfig:
    go2_ip: str
    go2_speaker_volume: int


class RealtimeVoiceAssistantRuntime:
    def __init__(self, settings: AssistantSettings) -> None:
        self._settings = settings
        self._loop: asyncio.AbstractEventLoop | None = None

        destinations = DestinationCatalog(settings.nav_destinations_path)
        registry = VisitorRegistry(
            settings.visitor_registry_path,
            destination_catalog=destinations,
            gallery_metadata_path=settings.gallery_metadata_path,
        )
        self._destinations = destinations
        self._session = AssistantSession()
        self._recognition = RecognitionRuntime(settings)
        self._navigation = NavigationRuntime(
            settings,
            destinations,
            recognition=self._recognition,
            emit_assistant_message=self._emit_runtime_line_sync,
            on_follow_update=lambda summary: setattr(self._session, "last_follow_verification", dict(summary)),
        )
        self._agent = ReceptionAgentRuntime(
            settings=settings,
            session=self._session,
            registry=registry,
            navigation=self._navigation,
            recognition=self._recognition,
            emit_assistant_message=self._emit_runtime_line_sync,
        )

        self._messages: list[BaseMessage] = []
        self._printed_ai_count = 0
        self._turn_lock = asyncio.Lock()

        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._tts_client = OpenAI(api_key=settings.openai_api_key)

        self._realtime_model = os.getenv("VOICE_REALTIME_MODEL", "gpt-realtime-mini").strip() or "gpt-realtime-mini"
        self._transcription_model = (
            os.getenv("VOICE_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe").strip()
            or "gpt-4o-mini-transcribe"
        )
        self._tts_model = os.getenv("VOICE_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
        self._voice_name = os.getenv("VOICE_NAME", os.getenv("VOICE_TTS_VOICE", "alloy")).strip() or "alloy"
        self._speak_system_messages = _env_bool("VOICE_SPEAK_SYSTEM_MESSAGES", False)
        self._playback_grace_s = max(0.0, _env_float("VOICE_STT_PLAYBACK_GRACE_S", 0.35))
        self._speak_wait_timeout_s = max(1.0, _env_float("VOICE_SPEAK_WAIT_TIMEOUT_S", 20.0))
        self._mic_blocked_until = 0.0

        self._vad_threshold = max(0.1, min(0.95, _env_float("VOICE_VAD_THRESHOLD", 0.5)))
        self._prefix_padding_ms = max(0, _env_int("VOICE_PREFIX_PADDING_MS", 180))
        self._silence_duration_ms = max(100, _env_int("VOICE_SILENCE_DURATION_MS", 150))
        self._realtime_input_rate = max(8000, _env_int("VOICE_REALTIME_INPUT_RATE", 24000))
        self._input_chunk_ms = max(10, _env_int("VOICE_INPUT_CHUNK_MS", 20))
        self._input_device, self._input_device_label = self._resolve_input_device()
        self._input_sample_rate = self._select_input_sample_rate(self._input_device)
        logging.info(
            "Voice input configured (device=%s, sample_rate=%s, realtime_input_rate=%s, chunk_ms=%s).",
            self._input_device_label,
            self._input_sample_rate,
            self._realtime_input_rate,
            self._input_chunk_ms,
        )

        self._speaker = self._build_speaker_backend()
        self._last_background_return_announcement: tuple[Any, ...] | None = None

    def _build_speaker_backend(self):  # type: ignore[no-untyped-def]
        try:
            from unitree_go2_robot_controller.speaker_backends import build_speaker_backend
        except Exception as exc:
            raise RuntimeError(
                "Failed to import unitree_go2_robot_controller speaker backend. "
                "Set UNITREE_GO2_CONTROLLER_SRC and UNITREE_GO2_CONTROLLER_SITE_PACKAGES correctly."
            ) from exc

        go2_ip = os.getenv("GO2_IP", "").strip()
        if not go2_ip:
            raise RuntimeError("GO2_IP is required for voice playback.")
        volume = max(0, min(_env_int("GO2_SPEAKER_VOLUME", 8), 10))
        return build_speaker_backend(_SpeakerConfig(go2_ip=go2_ip, go2_speaker_volume=volume))

    def _synthesize_tts_pcm(self, text: str) -> bytes:
        response = self._tts_client.audio.speech.create(
            model=self._tts_model,
            voice=self._voice_name,
            input=text,
            response_format="pcm",
        )
        if hasattr(response, "read"):
            data = response.read()
            if isinstance(data, (bytes, bytearray)):
                return bytes(data)
        if hasattr(response, "content"):
            data = getattr(response, "content")
            if isinstance(data, (bytes, bytearray)):
                return bytes(data)
        if isinstance(response, (bytes, bytearray)):
            return bytes(response)
        return b""

    async def _wait_for_speaker_idle(self, max_wait_s: float) -> None:
        deadline = time.monotonic() + max(0.1, float(max_wait_s))
        while self._speaker.is_busy() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._speaker.is_busy():
            logging.warning(
                "Speaker still busy after %.2fs; continuing to avoid blocking runtime.",
                max_wait_s,
            )

    def _resolve_input_device(self) -> tuple[int | None, str]:
        # Keep compatibility with previous config naming.
        raw = os.getenv("VOICE_INPUT_DEVICE", os.getenv("MIC_DEVICE_NAME", "default"))
        name = str(raw or "default").strip()
        if not name or name.lower() == "default":
            return None, "default"

        if name.isdigit():
            idx = int(name)
            try:
                dev = sd.query_devices(idx)
                return idx, f"{idx} ({dev.get('name', 'unknown')})"
            except Exception:
                return idx, str(idx)

        needle = name.lower()
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            dev_name = str(dev.get("name", ""))
            if needle in dev_name.lower():
                return idx, f"{idx} ({dev_name})"
        raise RuntimeError(f"Requested VOICE_INPUT_DEVICE/MIC_DEVICE_NAME not found: {name}")

    def _select_input_sample_rate(self, device: int | None) -> int:
        preferred = _env_int("VOICE_INPUT_SAMPLE_RATE", 24000)
        candidates: list[int] = []
        for rate in (preferred, 48000, 44100, 32000, 24000, 22050, 16000):
            rate_i = int(rate)
            if rate_i < 8000:
                continue
            if rate_i not in candidates:
                candidates.append(rate_i)

        last_exc: Exception | None = None
        for rate in candidates:
            try:
                sd.check_input_settings(
                    device=device,
                    channels=1,
                    dtype="int16",
                    samplerate=rate,
                )
                if rate != preferred:
                    logging.warning(
                        "Requested VOICE_INPUT_SAMPLE_RATE=%s unsupported for %s; using %s.",
                        preferred,
                        self._input_device_label,
                        rate,
                    )
                return rate
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(
            f"Unable to open input stream for {self._input_device_label}: {last_exc}"
        )

    def _resample_pcm16(self, samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
        if from_rate == to_rate:
            return samples
        if samples.size == 0:
            return samples
        if from_rate % to_rate == 0:
            step = from_rate // to_rate
            if step > 1:
                return samples[::step].copy()
        new_len = max(1, int(round(samples.size * float(to_rate) / float(from_rate))))
        x_old = np.arange(samples.size, dtype=np.float32)
        x_new = np.linspace(0.0, float(samples.size - 1), num=new_len, dtype=np.float32)
        resampled = np.interp(x_new, x_old, samples.astype(np.float32))
        return np.clip(resampled, -32768.0, 32767.0).astype(np.int16)

    async def _stream_microphone_audio(self, connection: Any) -> None:
        read_size = max(1, int(self._input_sample_rate * (self._input_chunk_ms / 1000.0)))
        stream = sd.InputStream(
            channels=1,
            samplerate=self._input_sample_rate,
            dtype="int16",
            device=self._input_device,
        )
        stream.start()
        logging.info(
            "Mic capture ready (device=%s, sample_rate=%s, chunk_ms=%s).",
            self._input_device_label,
            self._input_sample_rate,
            self._input_chunk_ms,
        )
        try:
            while True:
                if stream.read_available < read_size:
                    await asyncio.sleep(0.01)
                    continue
                data, _ = stream.read(read_size)
                mono = np.asarray(data, dtype=np.int16).reshape(-1)
                if self._input_sample_rate != self._realtime_input_rate:
                    mono = self._resample_pcm16(
                        mono,
                        from_rate=self._input_sample_rate,
                        to_rate=self._realtime_input_rate,
                    )
                if mono.size == 0:
                    continue
                try:
                    await connection.send(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(mono.tobytes()).decode("utf-8"),
                        }
                    )
                except Exception as exc:
                    if _is_connection_closed_exc(exc):
                        logging.warning("Realtime mic stream stopped: %s", exc)
                        break
                    raise
                await asyncio.sleep(0)
        finally:
            stream.stop()
            stream.close()

    async def _speak(self, text: str) -> None:
        spoken = str(text).strip()
        if not spoken:
            return
        print(f"assistant> {spoken}", flush=True)
        pcm = await asyncio.to_thread(self._synthesize_tts_pcm, spoken)
        if not pcm:
            return
        response_id = f"tts_{uuid.uuid4().hex}"
        self._speaker.clear()
        self._speaker.add_pcm16(response_id=response_id, pcm_bytes=pcm)
        await self._speaker.finalize_response(response_id)
        expected_audio_s = len(pcm) / float(24000 * 2)
        await self._wait_for_speaker_idle(max_wait_s=max(self._speak_wait_timeout_s, expected_audio_s + 3.0))
        self._mic_blocked_until = time.monotonic() + self._playback_grace_s

    def _emit_runtime_line_sync(self, text: str) -> None:
        spoken = str(text).strip()
        if not spoken:
            return
        loop = self._loop
        if loop is None or not loop.is_running():
            print(f"assistant> {spoken}", flush=True)
            return
        future = asyncio.run_coroutine_threadsafe(self._speak(spoken), loop)
        future.result()

    def _process_user_turn_sync(self, text: str) -> str:
        if self._session.phase in {SessionPhase.COMPLETED, SessionPhase.FAILED} or not self._messages:
            self._session.start_cycle()
            self._messages = []
            self._printed_ai_count = 0

        self._messages.append(HumanMessage(content=text))
        self._messages = self._agent.invoke(self._messages)
        reply, self._printed_ai_count = _extract_last_new_ai_message(
            self._messages,
            self._printed_ai_count,
        )
        return self._agent.consume_reply_for_output(reply)

    async def _handle_transcript(self, transcript: str) -> bool:
        user_text = transcript.strip()
        if not user_text:
            return False
        print(f"you(voice)> {user_text}", flush=True)

        async with self._turn_lock:
            reply = await asyncio.to_thread(self._process_user_turn_sync, user_text)

        if reply:
            await self._speak(reply)
        return False

    async def _watch_background_return(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            nav = self._session.last_nav_result
            if not isinstance(nav, dict):
                continue
            details = nav.get("details")
            if not isinstance(details, dict) or not bool(details.get("background")):
                continue

            status = str(nav.get("status") or "")
            if status not in {"succeeded", "failed", "timeout"}:
                continue

            key = (
                int(self._session.cycle_id),
                str(nav.get("destination_id") or ""),
                status,
                str(nav.get("message") or ""),
            )
            if key == self._last_background_return_announcement:
                continue

            if self._speaker.is_busy() or self._turn_lock.locked():
                continue

            if status == "succeeded":
                await self._speak("I am back at reception and ready for the next visitor.")
            else:
                await self._speak("I could not fully return to reception, but I am ready to assist the next visitor.")
            self._last_background_return_announcement = key

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._speaker.start()
        background_return_task = asyncio.create_task(self._watch_background_return())
        try:
            print(
                "system> Ready for the next visitor. Start speaking when a visitor is present. Press Ctrl+C to stop.",
                flush=True,
            )
            logging.info(
                "Opening OpenAI Realtime session (model=%s, transcription=%s).",
                self._realtime_model,
                self._transcription_model,
            )
            if self._speak_system_messages:
                await self._speak("Hello. Welcome. How can I help you today?")

            async with self._client.realtime.connect(model=self._realtime_model) as connection:
                await connection.session.update(
                    session={
                        "type": "realtime",
                        "instructions": VOICE_LAYER_PROMPT,
                        "output_modalities": ["audio"],
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": self._realtime_input_rate},
                                "noise_reduction": {"type": "near_field"},
                                "transcription": {
                                    "model": self._transcription_model,
                                    "language": "en",
                                },
                                "turn_detection": {
                                    "type": "server_vad",
                                    "threshold": self._vad_threshold,
                                    "prefix_padding_ms": self._prefix_padding_ms,
                                    "silence_duration_ms": self._silence_duration_ms,
                                    "create_response": False,
                                },
                            },
                            "output": {
                                "format": {"type": "audio/pcm", "rate": 24000},
                                "voice": self._voice_name,
                            },
                        },
                    }
                )
                logging.info(
                    "Realtime session ready (model=%s, transcription=%s, input_rate=%s).",
                    self._realtime_model,
                    self._transcription_model,
                    self._realtime_input_rate,
                )

                mic_task = asyncio.create_task(self._stream_microphone_audio(connection))
                try:
                    try:
                        async for event in connection:
                            if mic_task.done():
                                exc = mic_task.exception()
                                if exc is not None:
                                    raise RuntimeError(f"Microphone stream failed: {exc}") from exc
                                raise RuntimeError("Microphone stream terminated unexpectedly.")
                            event_type = str(getattr(event, "type", ""))
                            if event_type == "conversation.item.input_audio_transcription.completed":
                                transcript = str(getattr(event, "transcript", "")).strip()
                                if not transcript:
                                    continue
                                now = time.monotonic()
                                if self._speaker.is_busy() or now < self._mic_blocked_until:
                                    logging.info("Suppressed transcript while speaker is active: %s", transcript)
                                    continue
                                if self._turn_lock.locked():
                                    logging.info("Suppressed transcript while a turn is processing: %s", transcript)
                                    continue
                                should_stop = await self._handle_transcript(transcript)
                                if should_stop:
                                    break
                                continue

                            if event_type == "error":
                                logging.error("Realtime error event: %s", event)
                    except Exception as exc:
                        if _is_connection_closed_exc(exc):
                            logging.warning("Realtime connection closed: %s", exc)
                        else:
                            raise
                finally:
                    mic_task.cancel()
                    try:
                        await mic_task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:
                        if _is_connection_closed_exc(exc):
                            logging.warning("Mic task ended after connection close: %s", exc)
                        else:
                            raise
        finally:
            background_return_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await background_return_task
            self._loop = None
            await self._speaker.close()
            self._navigation.shutdown()


def _configure_logging() -> None:
    level_name = os.getenv("VOICE_LOG_LEVEL", "INFO").strip().upper() or "INFO"
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s: %(message)s")


def main() -> int:
    _configure_logging()
    settings = load_settings()
    _startup_checks(settings)
    runtime = RealtimeVoiceAssistantRuntime(settings)
    try:
        asyncio.run(runtime.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
