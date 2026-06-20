"""LiveKit runtime for Lola's always-on voice agent."""

from __future__ import annotations

import argparse
import asyncio
import time
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .asr import (
    FasterWhisperConfig,
    FasterWhisperTranscriber,
    MicrophoneConfig,
    UtteranceSegmenter,
    build_audio_preprocessor,
    _sounddevice_blocks,
)
from .events import AudioUtterance
from .intent import IntentParser, OllamaIntentConfig, OllamaIntentParser
from .pipeline import IntentToolOrchestrator, LogFn, VoiceAgent
from .tools import DryRunToolExecutor


@dataclass(frozen=True)
class LiveKitRuntimeConfig:
    agent_name: str = "lola"
    language: str = "en"
    audio_source: str = "local-mic"
    stt_provider: str = "local-faster-whisper"
    livekit_stt_model: str = "deepgram/nova-3"
    model: str = "base"
    model_device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 1
    sample_rate: int = 16_000
    debug_audio: bool = False
    device: int | str | None = None
    vad_mode: str = "adaptive"
    start_threshold: float = 0.015
    stop_threshold: float = 0.010
    silence_ms: int = 700
    min_speech_ms: int = 250
    max_utterance_ms: int = 12_000
    noise_multiplier: float = 5.0
    noise_update_alpha: float = 0.05
    denoise_mode: str = "off"
    denoise_strength: float = 1.0
    denoise_min_gain: float = 0.15
    noise_profile_ms: int = 1_000
    ollama_model: str = "llama3.2:3b"
    ollama_host: str = "http://localhost:11434"
    ollama_timeout: float = 8.0
    require_wake_word: bool = False
    debug_intent: bool = False


def build_livekit_orchestrator(
    config: LiveKitRuntimeConfig,
    log: LogFn = print,
) -> IntentToolOrchestrator:
    parser = build_livekit_parser(config, log=log)
    return IntentToolOrchestrator(
        parser=parser,
        tools=DryRunToolExecutor(),
        log=log,
    )


def build_livekit_parser(
    config: LiveKitRuntimeConfig,
    log: LogFn = print,
) -> OllamaIntentParser:
    fallback = IntentParser()
    return OllamaIntentParser(
        config=OllamaIntentConfig(
            model=config.ollama_model,
            host=config.ollama_host,
            timeout_seconds=config.ollama_timeout,
            require_wake_word=config.require_wake_word,
        ),
        fallback=fallback,
        log=log if config.debug_intent else None,
    )


def main(argv: list[str] | None = None) -> None:
    config, livekit_args = parse_args(argv)
    if config.audio_source == "livekit-room":
        if not livekit_args:
            livekit_args = ["console"]
        sys.argv = [sys.argv[0], *livekit_args]
        run_livekit_worker(config)
        return

    run_local_mic_runtime(config)


def parse_args(argv: list[str] | None = None) -> tuple[LiveKitRuntimeConfig, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run Lola as a LiveKit always-on voice agent.",
        add_help=True,
    )
    parser.add_argument(
        "--agent-name",
        default="lola",
        help="LiveKit agent name used for dispatch.",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Primary STT language code for the LiveKit runtime.",
    )
    parser.add_argument(
        "--audio-source",
        choices=("local-mic", "livekit-room"),
        default="local-mic",
        help="Where the runtime reads audio from.",
    )
    parser.add_argument(
        "--stt-provider",
        choices=("local-faster-whisper", "livekit-inference"),
        default="local-faster-whisper",
        help="STT backend used for LiveKit room audio.",
    )
    parser.add_argument(
        "--livekit-stt-model",
        default="deepgram/nova-3",
        help=(
            "LiveKit Inference STT model string when --stt-provider "
            "livekit-inference is selected."
        ),
    )
    parser.add_argument("--model", default="base", help="Local faster-whisper model size or path.")
    parser.add_argument("--model-device", default="cpu", help="Local faster-whisper device.")
    parser.add_argument("--compute-type", default="int8", help="Local faster-whisper compute type.")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--device", help="Local microphone input device index or name.")
    parser.add_argument(
        "--vad-mode",
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="Voice activity detection strategy for local microphone capture.",
    )
    parser.add_argument("--start-threshold", type=float, default=0.015)
    parser.add_argument("--stop-threshold", type=float, default=0.010)
    parser.add_argument("--silence-ms", type=int, default=700)
    parser.add_argument("--min-speech-ms", type=int, default=250)
    parser.add_argument("--max-utterance-ms", type=int, default=12_000)
    parser.add_argument("--noise-multiplier", type=float, default=5.0)
    parser.add_argument("--noise-update-alpha", type=float, default=0.05)
    parser.add_argument("--denoise", choices=("off", "spectral"), default="off")
    parser.add_argument("--denoise-strength", type=float, default=1.0)
    parser.add_argument("--denoise-min-gain", type=float, default=0.15)
    parser.add_argument("--noise-profile-ms", type=int, default=1_000)
    parser.add_argument(
        "--debug-audio",
        action="store_true",
        help="Print local VAD and ASR timing details.",
    )
    parser.add_argument(
        "--ollama-model",
        default="llama3.2:3b",
        help="Local Ollama model used for intent recognition.",
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama API host.",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=float,
        default=8.0,
        help="Seconds to wait for an Ollama intent response before falling back.",
    )
    parser.add_argument(
        "--intent-require-wake",
        action="store_true",
        help="Require a wake prefix before Ollama intent recognition.",
    )
    parser.add_argument(
        "--debug-intent",
        action="store_true",
        help="Print intent parser fallback/debug messages.",
    )

    args, livekit_args = parser.parse_known_args(argv)
    config = LiveKitRuntimeConfig(
        agent_name=args.agent_name,
        language=args.language,
        audio_source=args.audio_source,
        stt_provider=args.stt_provider,
        livekit_stt_model=args.livekit_stt_model,
        model=args.model,
        model_device=args.model_device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        sample_rate=args.sample_rate,
        debug_audio=args.debug_audio,
        device=_parse_device(args.device),
        vad_mode=args.vad_mode,
        start_threshold=args.start_threshold,
        stop_threshold=args.stop_threshold,
        silence_ms=args.silence_ms,
        min_speech_ms=args.min_speech_ms,
        max_utterance_ms=args.max_utterance_ms,
        noise_multiplier=args.noise_multiplier,
        noise_update_alpha=args.noise_update_alpha,
        denoise_mode=args.denoise,
        denoise_strength=args.denoise_strength,
        denoise_min_gain=args.denoise_min_gain,
        noise_profile_ms=args.noise_profile_ms,
        ollama_model=args.ollama_model,
        ollama_host=args.ollama_host,
        ollama_timeout=args.ollama_timeout,
        require_wake_word=args.intent_require_wake,
        debug_intent=args.debug_intent,
    )
    return config, livekit_args


def run_livekit_worker(config: LiveKitRuntimeConfig) -> None:
    try:
        from livekit import agents, rtc
    except ImportError as exc:
        raise RuntimeError(
            "LiveKit runtime dependencies are not installed. Run `uv sync` after "
            "installing the project dependencies."
        ) from exc

    server = agents.AgentServer()

    @server.rtc_session(agent_name=config.agent_name)
    async def lola_agent(ctx: agents.JobContext) -> None:
        await _run_room_agent(
            ctx=ctx,
            rtc=rtc,
            config=config,
            log=print,
        )

    agents.cli.run_app(server)


def run_local_mic_runtime(config: LiveKitRuntimeConfig) -> None:
    mic_config = MicrophoneConfig(
        sample_rate=config.sample_rate,
        block_ms=30,
        start_threshold=config.start_threshold,
        stop_threshold=config.stop_threshold,
        silence_ms=config.silence_ms,
        min_speech_ms=config.min_speech_ms,
        max_utterance_ms=config.max_utterance_ms,
        device=config.device,
        debug_audio=config.debug_audio,
        vad_mode=config.vad_mode,
        noise_multiplier=config.noise_multiplier,
        noise_update_alpha=config.noise_update_alpha,
        denoise_mode=config.denoise_mode,
        denoise_strength=config.denoise_strength,
        denoise_min_gain=config.denoise_min_gain,
        noise_profile_ms=config.noise_profile_ms,
    )
    transcriber = FasterWhisperTranscriber(
        FasterWhisperConfig(
            model_size=config.model,
            device=config.model_device,
            compute_type=config.compute_type,
            beam_size=config.beam_size,
            language=config.language,
        )
    )
    asr = MicrophoneASR(transcriber=transcriber, config=mic_config)
    parser = build_livekit_parser(config, log=print)
    agent = VoiceAgent(asr=asr, parser=parser, tools=DryRunToolExecutor(), log=print)
    print(
        "livekit: local mic listening; final transcripts are routed to Ollama "
        "intent recognition and dry-run tool plans"
    )
    agent.run()


async def _run_room_agent(
    *,
    ctx: Any,
    rtc: Any,
    config: LiveKitRuntimeConfig,
    log: LogFn,
) -> None:
    orchestrator = build_livekit_orchestrator(config, log=log)
    active_tool_task: asyncio.Task[Any] | None = None
    track_tasks: set[asyncio.Task[Any]] = set()

    async def cancel_active(reason: str) -> None:
        nonlocal active_tool_task
        if active_tool_task is not None and not active_tool_task.done():
            log(f"livekit: interrupting active tool work ({reason})")
            active_tool_task.cancel()
            try:
                await active_tool_task
            except asyncio.CancelledError:
                pass
        active_tool_task = None

    async def handle_final_text(text: str) -> None:
        nonlocal active_tool_task
        cleaned = text.strip()
        if not cleaned:
            return
        await cancel_active("new final transcript")
        active_tool_task = asyncio.create_task(
            _run_stub_tool_plan(orchestrator, cleaned, config.language, log)
        )

    async def handle_track(track: Any) -> None:
        await _consume_audio_track(
            rtc=rtc,
            track=track,
            config=config,
            on_interruption=lambda: cancel_active("new speech"),
            on_final_text=handle_final_text,
            log=log,
        )

    def on_track_subscribed(track: Any, *_: Any) -> None:
        if getattr(track, "kind", None) != rtc.TrackKind.KIND_AUDIO:
            return
        task = asyncio.create_task(handle_track(track))
        track_tasks.add(task)
        task.add_done_callback(track_tasks.discard)

    ctx.room.on("track_subscribed", on_track_subscribed)
    log(
        "livekit: listening; final transcripts are routed to Ollama intent "
        "recognition and dry-run tool plans"
    )

    stop_event = asyncio.Event()
    await stop_event.wait()


async def _consume_audio_track(
    *,
    rtc: Any,
    track: Any,
    config: LiveKitRuntimeConfig,
    on_interruption: Callable[[], Awaitable[None]],
    on_final_text: Callable[[str], Awaitable[None]],
    log: LogFn,
) -> None:
    if config.stt_provider == "livekit-inference":
        await _consume_audio_track_with_livekit_inference(
            rtc=rtc,
            track=track,
            config=config,
            on_interruption=on_interruption,
            on_final_text=on_final_text,
            log=log,
        )
        return

    await _consume_audio_track_with_local_faster_whisper(
        rtc=rtc,
        track=track,
        config=config,
        on_interruption=on_interruption,
        on_final_text=on_final_text,
        log=log,
    )


async def _consume_local_microphone(
    *,
    config: LiveKitRuntimeConfig,
    on_interruption: Callable[[], Awaitable[None]],
    on_final_text: Callable[[str], Awaitable[None]],
    log: LogFn,
) -> None:
    mic_config = MicrophoneConfig(
        sample_rate=config.sample_rate,
        block_ms=30,
        start_threshold=config.start_threshold,
        stop_threshold=config.stop_threshold,
        silence_ms=config.silence_ms,
        min_speech_ms=config.min_speech_ms,
        max_utterance_ms=config.max_utterance_ms,
        device=config.device,
        debug_audio=config.debug_audio,
        vad_mode=config.vad_mode,
        noise_multiplier=config.noise_multiplier,
        noise_update_alpha=config.noise_update_alpha,
        denoise_mode=config.denoise_mode,
        denoise_strength=config.denoise_strength,
        denoise_min_gain=config.denoise_min_gain,
        noise_profile_ms=config.noise_profile_ms,
    )
    segmenter = UtteranceSegmenter(
        mic_config,
        preprocessor=build_audio_preprocessor(mic_config),
    )
    transcriber = FasterWhisperTranscriber(
        FasterWhisperConfig(
            model_size=config.model,
            device=config.model_device,
            compute_type=config.compute_type,
            beam_size=config.beam_size,
            language=config.language,
        )
    )

    async def transcribe_utterance(utterance: AudioUtterance) -> None:
        if config.debug_audio:
            log(f"livekit: local ASR transcribing {utterance.duration_seconds:.2f}s")
        started = time.perf_counter()
        segment = await asyncio.to_thread(transcriber.transcribe, utterance)
        elapsed = time.perf_counter() - started
        if segment is None:
            if config.debug_audio:
                log(f"livekit: local ASR no transcript elapsed={elapsed:.2f}s")
            return
        log(f"livekit: final text={segment.text!r} elapsed={elapsed:.2f}s")
        await on_final_text(segment.text)

    for block in _sounddevice_blocks(mic_config):
        was_recording = segmenter.is_recording
        utterance = segmenter.accept(block)
        if not was_recording and segmenter.is_recording:
            await on_interruption()
            log("livekit: speech started")
        if utterance is not None:
            await transcribe_utterance(utterance)


async def _consume_audio_track_with_livekit_inference(
    *,
    rtc: Any,
    track: Any,
    config: LiveKitRuntimeConfig,
    on_interruption: Callable[[], Awaitable[None]],
    on_final_text: Callable[[str], Awaitable[None]],
    log: LogFn,
) -> None:
    try:
        from livekit.agents import inference
        from livekit.agents.stt import SpeechEventType
    except ImportError as exc:
        raise RuntimeError("LiveKit Inference STT dependencies are not installed") from exc

    stt = inference.STT(model=config.livekit_stt_model, language=config.language)
    stt_stream = stt.stream()
    audio_stream = rtc.AudioStream(track)

    async def read_stt_events() -> None:
        try:
            async for event in stt_stream:
                alternatives = getattr(event, "alternatives", None) or []
                text = ""
                if alternatives:
                    text = str(getattr(alternatives[0], "text", "")).strip()
                if event.type == SpeechEventType.START_OF_SPEECH:
                    await on_interruption()
                    log("livekit: speech started")
                elif event.type == SpeechEventType.INTERIM_TRANSCRIPT and text:
                    log(f"livekit: partial text={text!r}")
                elif event.type == SpeechEventType.FINAL_TRANSCRIPT and text:
                    log(f"livekit: final text={text!r}")
                    await on_final_text(text)
        finally:
            await stt_stream.aclose()

    reader = asyncio.create_task(read_stt_events())
    try:
        async for frame in audio_stream:
            stt_stream.push_frame(frame.frame)
    finally:
        stt_stream.end_input()
        await reader


async def _consume_audio_track_with_local_faster_whisper(
    *,
    rtc: Any,
    track: Any,
    config: LiveKitRuntimeConfig,
    on_interruption: Callable[[], Awaitable[None]],
    on_final_text: Callable[[str], Awaitable[None]],
    log: LogFn,
) -> None:
    audio_stream = rtc.AudioStream(track)
    mic_config = MicrophoneConfig(
        sample_rate=config.sample_rate,
        debug_audio=config.debug_audio,
    )
    segmenter = UtteranceSegmenter(
        mic_config,
        preprocessor=build_audio_preprocessor(mic_config),
    )
    transcriber = FasterWhisperTranscriber(
        FasterWhisperConfig(
            model_size=config.model,
            device=config.model_device,
            compute_type=config.compute_type,
            beam_size=config.beam_size,
            language=config.language,
        )
    )

    async def transcribe_utterance(utterance: AudioUtterance) -> None:
        if config.debug_audio:
            log(f"livekit: local ASR transcribing {utterance.duration_seconds:.2f}s")
        started = time.perf_counter()
        segment = await asyncio.to_thread(transcriber.transcribe, utterance)
        elapsed = time.perf_counter() - started
        if segment is None:
            if config.debug_audio:
                log(f"livekit: local ASR no transcript elapsed={elapsed:.2f}s")
            return
        log(f"livekit: final text={segment.text!r} elapsed={elapsed:.2f}s")
        await on_final_text(segment.text)

    try:
        async for frame in audio_stream:
            samples = _frame_to_mono_samples(frame.frame, target_sample_rate=config.sample_rate)
            was_recording = segmenter.is_recording
            utterance = segmenter.accept(samples)
            if not was_recording and segmenter.is_recording:
                await on_interruption()
                log("livekit: speech started")
            if utterance is not None:
                await transcribe_utterance(utterance)
    finally:
        utterance = segmenter.flush()
        if utterance is not None:
            await transcribe_utterance(utterance)


def _frame_to_mono_samples(frame: Any, target_sample_rate: int) -> tuple[float, ...]:
    import numpy as np

    data = bytes(frame.data)
    if not data:
        return ()
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    channels = int(getattr(frame, "num_channels", 1) or 1)
    if channels > 1 and audio.size >= channels:
        audio = audio[: audio.size - (audio.size % channels)]
        audio = audio.reshape(-1, channels).mean(axis=1)

    source_rate = int(getattr(frame, "sample_rate", target_sample_rate) or target_sample_rate)
    if source_rate != target_sample_rate and audio.size > 1:
        audio = _resample_linear(np, audio, source_rate, target_sample_rate)

    return tuple(float(sample) for sample in audio)


def _resample_linear(np: Any, audio: Any, source_rate: int, target_rate: int) -> Any:
    duration = audio.size / source_rate
    target_size = max(1, int(round(duration * target_rate)))
    source_x = np.linspace(0.0, duration, num=audio.size, endpoint=False)
    target_x = np.linspace(0.0, duration, num=target_size, endpoint=False)
    return np.interp(target_x, source_x, audio).astype(np.float32)


def _parse_device(device: str | None) -> int | str | None:
    if device is None:
        return None
    stripped = device.strip()
    if stripped.isdecimal():
        return int(stripped)
    return device


async def _run_stub_tool_plan(
    orchestrator: IntentToolOrchestrator,
    text: str,
    language: str,
    log: LogFn,
) -> None:
    result = orchestrator.handle_text(text, language=language)
    if result is None:
        return
    status = "ok" if result.ok else "error"
    log(f"{status}: {result.message}")


if __name__ == "__main__":
    main()
