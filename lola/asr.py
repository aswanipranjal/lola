"""ASR backends and microphone capture.

The console backend is a development stand-in for the real always-on audio
backend. It lets the rest of the pipeline be exercised before microphone,
VAD, and model choices are finalized.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
import os
import queue
import tempfile
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .events import AudioUtterance, SpeechSegment


class ASRBackend(Protocol):
    def listen(self) -> Iterator[SpeechSegment]:
        """Yield final or partial speech segments."""


class Transcriber(Protocol):
    def transcribe(self, utterance: AudioUtterance) -> SpeechSegment | None:
        """Turn one speech utterance into text."""


class ConsoleASR:
    """Read recognized phrases from stdin, one phrase per line."""

    def listen(self) -> Iterator[SpeechSegment]:
        while True:
            try:
                text = input("heard> ").strip()
            except EOFError:
                return

            if not text:
                continue
            if text.lower() in {"quit", "exit"}:
                return

            yield SpeechSegment(text=text, language=None, confidence=None, final=True)


class StaticASR:
    """Deterministic ASR source for tests and demos."""

    def __init__(self, phrases: list[str]) -> None:
        self._phrases = phrases

    def listen(self) -> Iterator[SpeechSegment]:
        for phrase in self._phrases:
            yield SpeechSegment(text=phrase, final=True)


@dataclass(frozen=True)
class MicrophoneConfig:
    sample_rate: int = 16_000
    capture_sample_rate: int | None = None
    block_ms: int = 30
    start_threshold: float = 0.035
    stop_threshold: float = 0.020
    start_confirm_ms: int = 120
    silence_ms: int = 700
    min_speech_ms: int = 250
    max_utterance_ms: int = 12_000
    device: int | str | None = None
    debug_audio: bool = False
    vad_mode: str = "adaptive"
    noise_multiplier: float = 8.0
    noise_update_alpha: float = 0.02
    noise_update_max_ratio: float = 2.5
    silero_start_probability: float = 0.50
    silero_stop_probability: float = 0.35
    denoise_mode: str = "off"
    denoise_strength: float = 1.0
    denoise_min_gain: float = 0.15
    noise_profile_ms: int = 1_000

    @property
    def block_size(self) -> int:
        return int(self.sample_rate * self.block_ms / 1000)

    @property
    def effective_capture_sample_rate(self) -> int:
        return self.capture_sample_rate or self.sample_rate

    @property
    def capture_block_size(self) -> int:
        return int(self.effective_capture_sample_rate * self.block_ms / 1000)

    @property
    def silence_blocks(self) -> int:
        return max(1, math.ceil(self.silence_ms / self.block_ms))

    @property
    def start_confirm_blocks(self) -> int:
        return max(1, math.ceil(self.start_confirm_ms / self.block_ms))

    @property
    def start_confirm_speech_blocks(self) -> int:
        return max(1, math.ceil(self.start_confirm_blocks * 0.5))

    @property
    def min_speech_samples(self) -> int:
        return int(self.sample_rate * self.min_speech_ms / 1000)

    @property
    def max_utterance_samples(self) -> int:
        return int(self.sample_rate * self.max_utterance_ms / 1000)


@dataclass(frozen=True)
class VADDecision:
    rms: float
    start_threshold: float
    stop_threshold: float
    noise_floor: float | None
    is_start: bool
    is_speech: bool
    speech_probability: float | None = None


class AudioPreprocessor(Protocol):
    def observe_noise(self, samples: Iterable[float]) -> None:
        """Observe idle-room audio for later cleanup."""

    def process(self, utterance: AudioUtterance) -> AudioUtterance:
        """Return a cleaned utterance."""


class VAD:
    def analyze(self, samples: Iterable[float], recording: bool) -> VADDecision:
        """Return speech decisions for an audio block."""
        raise NotImplementedError


class EnergyVAD(VAD):
    """Small RMS-based VAD for the first microphone MVP."""

    def __init__(self, start_threshold: float, stop_threshold: float) -> None:
        self._start_threshold = start_threshold
        self._stop_threshold = stop_threshold

    def analyze(self, samples: Iterable[float], recording: bool) -> VADDecision:
        level = rms(samples)
        return VADDecision(
            rms=level,
            start_threshold=self._start_threshold,
            stop_threshold=self._stop_threshold,
            noise_floor=None,
            is_start=level >= self._start_threshold,
            is_speech=level >= self._stop_threshold,
        )


class AdaptiveEnergyVAD(VAD):
    """RMS VAD with an idle noise floor estimate."""

    def __init__(
        self,
        min_start_threshold: float,
        min_stop_threshold: float,
        noise_multiplier: float,
        noise_update_alpha: float,
        noise_update_max_ratio: float = 2.5,
    ) -> None:
        self._min_start_threshold = min_start_threshold
        self._min_stop_threshold = min_stop_threshold
        self._noise_multiplier = noise_multiplier
        self._noise_update_alpha = noise_update_alpha
        self._noise_update_max_ratio = max(1.0, noise_update_max_ratio)
        self._noise_floor: float | None = None

    def analyze(self, samples: Iterable[float], recording: bool) -> VADDecision:
        level = rms(samples)
        if self._noise_floor is None:
            self._noise_floor = max(level, 0.00001)

        start_threshold = max(
            self._min_start_threshold,
            self._noise_floor * self._noise_multiplier,
        )
        stop_threshold = max(
            self._min_stop_threshold,
            self._noise_floor * max(1.5, self._noise_multiplier * 0.55),
        )
        is_start = level >= start_threshold
        is_speech = level >= stop_threshold

        can_update_noise = level <= max(
            self._noise_floor * self._noise_update_max_ratio,
            self._min_stop_threshold,
        )
        if not recording and not is_start and can_update_noise:
            self._noise_floor = _smooth(
                previous=self._noise_floor,
                current=max(level, 0.00001),
                alpha=self._noise_update_alpha,
            )

        return VADDecision(
            rms=level,
            start_threshold=start_threshold,
            stop_threshold=stop_threshold,
            noise_floor=self._noise_floor,
            is_start=is_start,
            is_speech=is_speech,
        )


class SileroVAD(VAD):
    """Neural speech-probability VAD backed by silero-vad."""

    def __init__(
        self,
        sample_rate: int,
        start_probability: float,
        stop_probability: float,
        model_factory: Callable[[], Any] | None = None,
    ) -> None:
        if sample_rate not in {8_000, 16_000}:
            raise ValueError("Silero VAD supports only 8000 Hz and 16000 Hz audio")
        self._sample_rate = sample_rate
        self._start_probability = min(1.0, max(0.0, start_probability))
        self._stop_probability = min(1.0, max(0.0, stop_probability))
        self._model_factory = model_factory
        self._model: Any | None = None
        self._torch: Any | None = None
        self._window_size = 512 if sample_rate == 16_000 else 256
        self._history: list[float] = []

    def analyze(self, samples: Iterable[float], recording: bool) -> VADDecision:
        values = tuple(_flatten(samples))
        level = rms(values)
        probability = self._speech_probability(values)
        return VADDecision(
            rms=level,
            start_threshold=self._start_probability,
            stop_threshold=self._stop_probability,
            noise_floor=None,
            is_start=probability >= self._start_probability,
            is_speech=probability >= self._stop_probability,
            speech_probability=probability,
        )

    def _speech_probability(self, samples: tuple[float, ...]) -> float:
        self._history.extend(samples)
        if len(self._history) > self._window_size:
            self._history = self._history[-self._window_size :]

        window = self._history
        if len(window) < self._window_size:
            window = [0.0] * (self._window_size - len(window)) + window

        model = self._get_model()
        torch = self._get_torch()
        tensor = torch.as_tensor(window, dtype=torch.float32)
        with torch.no_grad():
            output = model(tensor, self._sample_rate)
        return _coerce_probability(output)

    def _get_model(self) -> Any:
        if self._model is None:
            factory = self._model_factory or _load_silero_vad_model_factory()
            self._model = factory()
        return self._model

    def _get_torch(self) -> Any:
        if self._torch is None:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "Silero VAD requires the optional 'torch' dependency. "
                    "Install project dependencies before using --vad-mode silero."
                ) from exc
            self._torch = torch
        return self._torch


class NoOpAudioPreprocessor:
    def observe_noise(self, samples: Iterable[float]) -> None:
        return

    def process(self, utterance: AudioUtterance) -> AudioUtterance:
        return utterance


class SpectralNoiseReducer:
    """Stationary-noise reducer using an idle-room spectral profile."""

    def __init__(
        self,
        sample_rate: int,
        profile_samples: int,
        strength: float,
        min_gain: float,
        debug: bool = False,
    ) -> None:
        self._sample_rate = sample_rate
        self._profile_samples = max(1, profile_samples)
        self._strength = max(0.0, strength)
        self._min_gain = min(1.0, max(0.0, min_gain))
        self._debug = debug
        self._noise_samples: list[float] = []

    def observe_noise(self, samples: Iterable[float]) -> None:
        self._noise_samples.extend(_flatten(samples))
        if len(self._noise_samples) > self._profile_samples:
            self._noise_samples = self._noise_samples[-self._profile_samples :]

    def process(self, utterance: AudioUtterance) -> AudioUtterance:
        if len(self._noise_samples) < 256 or len(utterance.samples) < 256:
            return utterance

        np = _load_numpy()
        audio = np.asarray(utterance.samples, dtype=np.float32)
        noise = np.asarray(self._noise_samples, dtype=np.float32)
        cleaned = _spectral_subtract(
            np=np,
            audio=audio,
            noise=noise,
            strength=self._strength,
            min_gain=self._min_gain,
        )
        cleaned = _match_rms(np, cleaned, target_rms=max(rms(utterance.samples), 0.001))
        if self._debug:
            print(
                "denoise: spectral "
                f"noise={len(self._noise_samples) / self._sample_rate:.2f}s "
                f"rms_in={rms(utterance.samples):.5f} "
                f"rms_out={rms(cleaned):.5f}"
            )
        return AudioUtterance(
            samples=tuple(float(sample) for sample in cleaned),
            sample_rate=utterance.sample_rate,
        )


class UtteranceSegmenter:
    """Convert audio blocks into complete speech utterances."""

    def __init__(
        self,
        config: MicrophoneConfig,
        vad: VAD | None = None,
        preprocessor: AudioPreprocessor | None = None,
    ) -> None:
        self._config = config
        self._vad = vad or build_vad(config)
        self._preprocessor = preprocessor or NoOpAudioPreprocessor()
        self._recording = False
        self._silence_blocks = 0
        self._start_blocks = 0
        self._pending_blocks = 0
        self._pending_speech_blocks = 0
        self._pending_gap_blocks = 0
        self._buffer: list[float] = []
        self._pending_start_buffer: list[float] = []
        self._blocks_seen = 0
        self._last_level_log = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def accept(self, block: Iterable[float]) -> AudioUtterance | None:
        samples = tuple(_flatten(block))
        if not samples:
            return None

        decision = self._vad.analyze(samples, recording=self._recording)
        self._log_level(decision)

        started_with_pending = False
        if not self._recording:
            if not decision.is_start and not self._pending_start_buffer:
                self._preprocessor.observe_noise(samples)
                return None

            if not decision.is_speech:
                self._pending_gap_blocks += 1
                if self._pending_gap_blocks > 1:
                    self._reset_pending_start()
                    self._preprocessor.observe_noise(samples)
                    return None
            else:
                self._pending_gap_blocks = 0

            if decision.is_start:
                self._start_blocks += 1
            if decision.is_speech:
                self._pending_speech_blocks += 1
            self._pending_blocks += 1
            self._pending_start_buffer.extend(samples)
            if self._pending_blocks < self._config.start_confirm_blocks:
                return None
            if (
                self._start_blocks < 1
                or self._pending_speech_blocks < self._config.start_confirm_speech_blocks
            ):
                self._reset_pending_start()
                return None
            self._recording = True
            self._silence_blocks = 0
            self._buffer = list(self._pending_start_buffer)
            confirmed_start_blocks = self._start_blocks
            confirmed_speech_blocks = self._pending_speech_blocks
            self._reset_pending_start()
            started_with_pending = True
            if self._config.debug_audio:
                print(
                    f"vad: speech started rms={decision.rms:.5f} "
                    f"start={decision.start_threshold:.5f} "
                    f"confirmed_blocks={self._config.start_confirm_blocks} "
                    f"start_blocks={confirmed_start_blocks} "
                    f"speech_blocks={confirmed_speech_blocks}"
                )

        if not started_with_pending:
            self._buffer.extend(samples)

        if decision.is_speech:
            self._silence_blocks = 0
        else:
            self._silence_blocks += 1

        reached_silence = self._silence_blocks >= self._config.silence_blocks
        reached_limit = len(self._buffer) >= self._config.max_utterance_samples
        if not reached_silence and not reached_limit:
            return None

        utterance = self._preprocessor.process(self._flush())
        if len(utterance.samples) < self._config.min_speech_samples:
            if self._config.debug_audio:
                print(
                    "vad: dropped short utterance "
                    f"duration={utterance.duration_seconds:.2f}s"
                )
            return None
        if self._config.debug_audio:
            print(f"vad: utterance ready duration={utterance.duration_seconds:.2f}s")
        return utterance

    def flush(self) -> AudioUtterance | None:
        if not self._recording or not self._buffer:
            return None
        utterance = self._preprocessor.process(self._flush())
        if len(utterance.samples) < self._config.min_speech_samples:
            return None
        return utterance

    def _flush(self) -> AudioUtterance:
        utterance = AudioUtterance(
            samples=tuple(self._buffer),
            sample_rate=self._config.sample_rate,
        )
        self._recording = False
        self._silence_blocks = 0
        self._reset_pending_start()
        self._buffer = []
        return utterance

    def _reset_pending_start(self) -> None:
        self._start_blocks = 0
        self._pending_blocks = 0
        self._pending_speech_blocks = 0
        self._pending_gap_blocks = 0
        self._pending_start_buffer = []

    def _log_level(self, decision: VADDecision) -> None:
        if not self._config.debug_audio:
            return
        self._blocks_seen += 1
        now = time.monotonic()
        if now - self._last_level_log >= 0.5:
            self._last_level_log = now
            state = "recording" if self._recording else "idle"
            noise = (
                "n/a"
                if decision.noise_floor is None
                else f"{decision.noise_floor:.5f}"
            )
            speech_probability = (
                ""
                if decision.speech_probability is None
                else f" speech_p={decision.speech_probability:.3f}"
            )
            print(
                f"audio: rms={decision.rms:.5f} state={state} "
                f"noise={noise} start={decision.start_threshold:.5f} "
                f"stop={decision.stop_threshold:.5f}"
                f"{speech_probability}"
            )


class MicrophoneASR:
    """Always-on microphone source with energy VAD and pluggable transcription."""

    def __init__(
        self,
        transcriber: Transcriber,
        config: MicrophoneConfig | None = None,
        audio_blocks: Callable[[], Iterator[Iterable[float]]] | None = None,
    ) -> None:
        self._transcriber = transcriber
        self._config = config or MicrophoneConfig()
        self._audio_blocks = audio_blocks

    def listen(self) -> Iterator[SpeechSegment]:
        for utterance in self.listen_utterances():
            if self._config.debug_audio:
                print(f"asr: transcribing {utterance.duration_seconds:.2f}s utterance")
            started = time.perf_counter()
            segment = self._transcriber.transcribe(utterance)
            elapsed = time.perf_counter() - started
            if segment is not None:
                if self._config.debug_audio:
                    language = segment.language or "unknown"
                    print(
                        f"asr: transcript elapsed={elapsed:.2f}s "
                        f"language={language} text={segment.text!r}"
                    )
                yield segment
            elif self._config.debug_audio:
                print(f"asr: no transcript elapsed={elapsed:.2f}s")

    def listen_utterances(self) -> Iterator[AudioUtterance]:
        segmenter = UtteranceSegmenter(
            self._config,
            preprocessor=build_audio_preprocessor(self._config),
        )
        try:
            for block in self._blocks():
                utterance = segmenter.accept(block)
                if utterance is not None:
                    yield utterance
        finally:
            utterance = segmenter.flush()
            if utterance is not None:
                yield utterance

    def _blocks(self) -> Iterator[Iterable[float]]:
        if self._audio_blocks is not None:
            yield from self._audio_blocks()
            return
        yield from _sounddevice_blocks(self._config)


class FixedTranscriptTranscriber:
    """Development transcriber for testing microphone/VAD plumbing."""

    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, utterance: AudioUtterance) -> SpeechSegment | None:
        return SpeechSegment(
            text=self._text,
            language=None,
            confidence=None,
            final=True,
        )


@dataclass(frozen=True)
class MoonshineConfig:
    language: str = "en"
    model: str = "small-streaming"
    update_interval: float = 0.25
    sample_rate: int = 16_000
    block_size: int = 480
    device: int | str | None = None
    debug_audio: bool = False
    print_stream: bool = False
    word_timestamps: bool = False


class MoonshineMicASR:
    """Streaming microphone ASR using Moonshine Voice."""

    def __init__(
        self,
        config: MoonshineConfig | None = None,
        mic_factory: Callable[..., Any] | None = None,
        model_resolver: Callable[..., tuple[str, Any]] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self._config = config or MoonshineConfig()
        self._mic_factory = mic_factory
        self._model_resolver = model_resolver
        self._log = log

    def listen(self) -> Iterator[SpeechSegment]:
        event_queue: queue.Queue[SpeechSegment | BaseException] = queue.Queue()
        sink = _MoonshineEventSink(
            event_queue=event_queue,
            language=self._config.language,
            print_stream=self._config.print_stream or self._config.debug_audio,
            print_words=self._config.word_timestamps,
            log=self._log,
        )
        mic = self._build_mic()
        mic.add_listener(sink)
        if self._config.debug_audio:
            self._log(
                "moonshine: listening "
                f"language={self._config.language} model={self._config.model} "
                f"sample_rate={self._config.sample_rate} "
                f"block_size={self._config.block_size} "
                f"update_interval={self._config.update_interval:.2f}s "
                f"device={self._config.device!r}"
            )

        started = False
        try:
            mic.start()
            started = True
            while True:
                try:
                    item = event_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if isinstance(item, BaseException):
                    raise RuntimeError("Moonshine streaming ASR failed") from item
                yield item
        finally:
            if started:
                try:
                    mic.stop()
                except Exception as exc:  # pragma: no cover - defensive cleanup
                    if self._config.debug_audio:
                        self._log(f"moonshine: stop failed: {exc}")
            _close_moonshine_mic(mic)

    def _build_mic(self) -> Any:
        model_path, model_arch = self._resolve_model()
        options = {}
        if self._config.word_timestamps:
            options["word_timestamps"] = "true"

        factory = self._mic_factory or _load_moonshine_mic_transcriber()
        return factory(
            model_path=model_path,
            model_arch=model_arch,
            update_interval=self._config.update_interval,
            device=self._config.device,
            samplerate=self._config.sample_rate,
            channels=1,
            blocksize=self._config.block_size,
            options=options or None,
        )

    def _resolve_model(self) -> tuple[str, Any]:
        resolver = self._model_resolver or _load_moonshine_model_resolver()
        return resolver(
            wanted_language=self._config.language,
            wanted_model_arch=_moonshine_model_arch(self._config.model),
        )


@dataclass(frozen=True)
class SherpaConfig:
    tokens: str | None = None
    encoder: str | None = None
    decoder: str | None = None
    joiner: str | None = None
    language: str = "en"
    sample_rate: int = 16_000
    block_size: int = 1_600
    device: int | str | None = None
    provider: str = "cpu"
    num_threads: int = 2
    decoding_method: str = "greedy_search"
    max_active_paths: int = 4
    endpoint_silence: float = 1.2
    endpoint_rule1_silence: float = 2.4
    endpoint_max_utterance: float = 20.0
    hotwords_file: str = ""
    hotwords_score: float = 1.5
    blank_penalty: float = 0.0
    vad_model: str | None = None
    vad_buffer_seconds: float = 30.0
    debug_audio: bool = False
    print_stream: bool = False


class SherpaStreamingASR:
    """Streaming microphone ASR using sherpa-onnx online transducer models."""

    def __init__(
        self,
        config: SherpaConfig | None = None,
        recognizer_factory: Callable[..., Any] | None = None,
        sherpa_module_factory: Callable[[], Any] | None = None,
        audio_blocks: Callable[[], Iterator[Iterable[float]]] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self._config = config or SherpaConfig()
        self._recognizer_factory = recognizer_factory
        self._sherpa_module_factory = sherpa_module_factory
        self._audio_blocks = audio_blocks
        self._log = log

    def listen(self) -> Iterator[SpeechSegment]:
        recognizer = self._build_recognizer()
        vad_gate = self._build_vad_gate()
        if self._config.debug_audio:
            self._log(
                "sherpa: listening "
                f"language={self._config.language} provider={self._config.provider} "
                f"sample_rate={self._config.sample_rate} "
                f"block_size={self._config.block_size} "
                f"device={self._config.device!r} "
                f"vad={'on' if vad_gate is not None else 'off'}"
            )

        if vad_gate is None:
            yield from self._listen_with_endpointing(recognizer)
            return

        yield from self._listen_with_vad_gate(recognizer, vad_gate)

    def _listen_with_endpointing(self, recognizer: Any) -> Iterator[SpeechSegment]:
        stream = recognizer.create_stream()
        last_text = ""
        line_id = time.monotonic_ns()
        started = time.perf_counter()

        for block in self._blocks():
            samples = _to_float32_array(tuple(_flatten(block)))
            stream.accept_waveform(self._config.sample_rate, samples)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)

            text = _sherpa_result_text(recognizer, stream)
            if text and text != last_text:
                last_text = text
                self._log_sherpa_stream("partial", line_id, started, text)

            if not recognizer.is_endpoint(stream):
                continue

            if last_text:
                self._log_sherpa_stream("final", line_id, started, last_text)
                yield SpeechSegment(
                    text=last_text,
                    language=self._config.language,
                    confidence=None,
                    final=True,
                )
            recognizer.reset(stream)
            last_text = ""
            line_id = time.monotonic_ns()
            started = time.perf_counter()

    def _listen_with_vad_gate(
        self,
        recognizer: Any,
        vad_gate: "_SherpaVadGate",
    ) -> Iterator[SpeechSegment]:
        for block in self._blocks():
            samples = _to_float32_array(tuple(_flatten(block)))
            for speech_samples in vad_gate.accept(samples):
                started = time.perf_counter()
                line_id = time.monotonic_ns()
                text = self._transcribe_speech_segment(recognizer, speech_samples)
                if not text:
                    continue
                self._log_sherpa_stream("final", line_id, started, text)
                yield SpeechSegment(
                    text=text,
                    language=self._config.language,
                    confidence=None,
                    final=True,
                )

    def _transcribe_speech_segment(self, recognizer: Any, samples: Any) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(self._config.sample_rate, samples)
        if hasattr(stream, "input_finished"):
            stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return _sherpa_result_text(recognizer, stream)

    def _build_recognizer(self) -> Any:
        self._require_model_files()
        factory = self._recognizer_factory or _load_sherpa_online_recognizer_factory()
        return factory(
            tokens=self._config.tokens,
            encoder=self._config.encoder,
            decoder=self._config.decoder,
            joiner=self._config.joiner,
            num_threads=self._config.num_threads,
            sample_rate=self._config.sample_rate,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=self._config.endpoint_rule1_silence,
            rule2_min_trailing_silence=self._config.endpoint_silence,
            rule3_min_utterance_length=self._config.endpoint_max_utterance,
            decoding_method=self._config.decoding_method,
            max_active_paths=self._config.max_active_paths,
            provider=self._config.provider,
            hotwords_file=self._config.hotwords_file,
            hotwords_score=self._config.hotwords_score,
            blank_penalty=self._config.blank_penalty,
        )

    def _build_vad_gate(self) -> "_SherpaVadGate | None":
        if not self._config.vad_model:
            return None
        return _SherpaVadGate(
            model_path=self._config.vad_model,
            sample_rate=self._config.sample_rate,
            buffer_seconds=self._config.vad_buffer_seconds,
            module_factory=self._sherpa_module_factory,
            log=self._log,
            debug=self._config.debug_audio,
        )

    def _require_model_files(self) -> None:
        required = {
            "tokens": self._config.tokens,
            "encoder": self._config.encoder,
            "decoder": self._config.decoder,
            "joiner": self._config.joiner,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            flags = ", ".join(f"--sherpa-{name}" for name in missing)
            raise RuntimeError(f"Sherpa ASR requires local model files: {flags}")

        absent = [str(value) for value in required.values() if value and not Path(value).is_file()]
        if absent:
            joined = ", ".join(absent)
            raise RuntimeError(f"Sherpa ASR model file(s) not found: {joined}")

    def _blocks(self) -> Iterator[Iterable[float]]:
        if self._audio_blocks is not None:
            yield from self._audio_blocks()
            return
        mic_config = MicrophoneConfig(
            sample_rate=self._config.sample_rate,
            block_ms=max(1, round(self._config.block_size * 1000 / self._config.sample_rate)),
            device=self._config.device,
            debug_audio=self._config.debug_audio,
        )
        yield from _sounddevice_blocks(mic_config)

    def _log_sherpa_stream(
        self,
        label: str,
        line_id: int,
        started: float,
        text: str,
    ) -> None:
        if not (self._config.print_stream or self._config.debug_audio):
            return
        latency_ms = round((time.perf_counter() - started) * 1000)
        self._log(f"sherpa: {label} line={line_id} latency={latency_ms}ms text={text!r}")


class _SherpaVadGate:
    def __init__(
        self,
        model_path: str,
        sample_rate: int,
        buffer_seconds: float,
        module_factory: Callable[[], Any] | None,
        log: Callable[[str], None],
        debug: bool,
    ) -> None:
        self._model_path = model_path
        self._sample_rate = sample_rate
        self._buffer_seconds = buffer_seconds
        self._module_factory = module_factory
        self._log = log
        self._debug = debug
        self._vad: Any | None = None
        self._speech_detected = False

    def accept(self, samples: Any) -> Iterator[Any]:
        vad = self._get_vad()
        vad.accept_waveform(samples)
        self._log_state(vad)
        while not vad.empty():
            segment = vad.front
            yield segment.samples
            vad.pop()

    def _get_vad(self) -> Any:
        if self._vad is None:
            if not Path(self._model_path).is_file():
                raise RuntimeError(f"Sherpa VAD model file not found: {self._model_path}")
            module = (self._module_factory or _load_sherpa_module)()
            config = module.VadModelConfig()
            config.silero_vad.model = self._model_path
            config.sample_rate = self._sample_rate
            self._vad = module.VoiceActivityDetector(
                config,
                buffer_size_in_seconds=self._buffer_seconds,
            )
        return self._vad

    def _log_state(self, vad: Any) -> None:
        if not self._debug or not hasattr(vad, "is_speech_detected"):
            return
        detected = bool(vad.is_speech_detected())
        if detected == self._speech_detected:
            return
        self._speech_detected = detected
        state = "speech" if detected else "silence"
        self._log(f"sherpa-vad: {state}")


class _MoonshineEventSink:
    def __init__(
        self,
        event_queue: queue.Queue[SpeechSegment | BaseException],
        language: str,
        print_stream: bool,
        print_words: bool,
        log: Callable[[str], None],
    ) -> None:
        self._event_queue = event_queue
        self._language = language
        self._print_stream = print_stream
        self._print_words = print_words
        self._log = log

    def __call__(self, event: Any) -> None:
        event_name = type(event).__name__
        if event_name == "Error":
            self._event_queue.put(getattr(event, "error", RuntimeError("unknown error")))
            return

        line = getattr(event, "line", None)
        if line is None:
            return

        if event_name == "LineTextChanged":
            self._log_stream_line("partial", line)
            return
        if event_name == "LineCompleted":
            self._log_stream_line("final", line)
            text = getattr(line, "text", "").strip()
            if text:
                self._event_queue.put(
                    SpeechSegment(
                        text=text,
                        language=self._language,
                        confidence=None,
                        final=True,
                    )
                )

    def _log_stream_line(self, label: str, line: Any) -> None:
        if not self._print_stream:
            return

        text = getattr(line, "text", "").strip()
        latency = getattr(line, "last_transcription_latency_ms", None)
        latency_part = "" if latency is None else f" latency={latency}ms"
        line_id = getattr(line, "line_id", None)
        line_part = "" if line_id is None else f" line={line_id}"
        self._log(f"moonshine: {label}{line_part}{latency_part} text={text!r}")

        if self._print_words:
            words = _format_moonshine_words(line)
            if words:
                self._log(f"moonshine: words {words}")


@dataclass(frozen=True)
class FasterWhisperConfig:
    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 1
    language: str | None = None
    vad_filter: bool = True
    vad_parameters: dict[str, Any] | None = None


class FasterWhisperTranscriber:
    """Transcribe complete utterances with faster-whisper."""

    def __init__(
        self,
        config: FasterWhisperConfig | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config or FasterWhisperConfig()
        self._model_factory = model_factory
        self._model: Any | None = None

    def transcribe(self, utterance: AudioUtterance) -> SpeechSegment | None:
        if utterance.sample_rate != 16_000:
            raise ValueError("faster-whisper expects 16 kHz audio samples")

        audio = _to_float32_array(utterance.samples)
        model = self._get_model()
        segments, info = model.transcribe(
            audio,
            beam_size=self._config.beam_size,
            language=self._config.language,
            vad_filter=self._config.vad_filter,
            vad_parameters=self._config.vad_parameters,
            condition_on_previous_text=False,
        )
        segment_list = list(segments)
        text = " ".join(segment.text.strip() for segment in segment_list).strip()
        if not text:
            return None

        return SpeechSegment(
            text=text,
            language=getattr(info, "language", None),
            confidence=getattr(info, "language_probability", None),
            final=True,
        )

    def _get_model(self) -> Any:
        if self._model is None:
            factory = self._model_factory or _load_faster_whisper_model_factory()
            self._model = factory(
                self._config.model_size,
                device=self._config.device,
                compute_type=self._config.compute_type,
            )
        return self._model


@dataclass(frozen=True)
class ParakeetConfig:
    model_name: str = "nvidia/parakeet-tdt_ctc-110m"
    device: str | None = None
    batch_size: int = 1
    language: str = "en"


class ParakeetTranscriber:
    """Transcribe complete utterances with NVIDIA NeMo Parakeet."""

    def __init__(
        self,
        config: ParakeetConfig | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config or ParakeetConfig()
        self._model_factory = model_factory
        self._model: Any | None = None

    def transcribe(self, utterance: AudioUtterance) -> SpeechSegment | None:
        if utterance.sample_rate != 16_000:
            raise ValueError("ParakeetTranscriber expects 16 kHz audio samples")

        model = self._get_model()
        path = _write_temp_wav(utterance)
        try:
            with _suppress_noisy_asr_output():
                result = model.transcribe([path], batch_size=self._config.batch_size)
        finally:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

        text = _parakeet_result_text(result)
        if not text:
            return None
        return SpeechSegment(
            text=text,
            language=self._config.language,
            confidence=None,
            final=True,
        )

    def _get_model(self) -> Any:
        if self._model is None:
            factory = self._model_factory or _load_parakeet_model_factory()
            self._model = factory(self._config.model_name)
            if self._config.device and hasattr(self._model, "to"):
                self._model.to(self._config.device)
        return self._model


def _sounddevice_blocks(config: MicrophoneConfig) -> Iterator[Iterable[float]]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "MicrophoneASR requires the optional 'sounddevice' dependency. "
            "Install project dependencies before using --input mic."
        ) from exc

    devices = sd.query_devices()
    capture_sample_rate = _resolve_capture_sample_rate(sd, config)
    capture_block_size = int(capture_sample_rate * config.block_ms / 1000)
    if config.debug_audio:
        print(f"audio: opening input stream device={config.device!r}")
        print(
            "audio: "
            f"capture_sample_rate={capture_sample_rate} "
            f"capture_block_size={capture_block_size} "
            f"processing_sample_rate={config.sample_rate} "
            f"processing_block_size={config.block_size}"
        )
        print_input_devices(devices)

    audio_queue: queue.Queue[Iterable[float]] = queue.Queue()

    def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            print(f"audio warning: {status}")
        samples = tuple(_flatten(indata))
        if capture_sample_rate != config.sample_rate:
            samples = tuple(
                _resample_linear(
                    samples,
                    source_rate=capture_sample_rate,
                    target_rate=config.sample_rate,
                )
            )
        audio_queue.put(samples)

    with sd.InputStream(
        samplerate=capture_sample_rate,
        blocksize=capture_block_size,
        channels=1,
        dtype="float32",
        device=config.device,
        callback=callback,
    ):
        if config.debug_audio:
            print("audio: input stream opened")
        while True:
            try:
                yield audio_queue.get(timeout=0.5)
            except queue.Empty:
                time.sleep(0.01)


def _resolve_capture_sample_rate(sd: Any, config: MicrophoneConfig) -> int:
    if config.capture_sample_rate:
        return config.capture_sample_rate
    try:
        device = sd.query_devices(config.device, "input")
    except Exception:
        return config.sample_rate
    default_sample_rate = device.get("default_samplerate") if isinstance(device, dict) else None
    if isinstance(default_sample_rate, int | float) and default_sample_rate > 0:
        return int(round(default_sample_rate))
    return config.sample_rate


def _resample_linear(
    samples: Iterable[float],
    *,
    source_rate: int,
    target_rate: int,
) -> tuple[float, ...]:
    values = tuple(_flatten(samples))
    if source_rate == target_rate or not values:
        return values
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")

    output_length = max(1, int(round(len(values) * target_rate / source_rate)))
    if output_length == 1:
        return (values[0],)

    ratio = source_rate / target_rate
    result: list[float] = []
    last_index = len(values) - 1
    for index in range(output_length):
        position = index * ratio
        left = min(last_index, int(math.floor(position)))
        right = min(last_index, left + 1)
        fraction = position - left
        result.append(values[left] * (1.0 - fraction) + values[right] * fraction)
    return tuple(result)


def rms(samples: Iterable[float]) -> float:
    total = 0.0
    count = 0
    for sample in _flatten(samples):
        total += sample * sample
        count += 1
    if count == 0:
        return 0.0
    return math.sqrt(total / count)


def build_vad(config: MicrophoneConfig) -> VAD:
    if config.vad_mode == "fixed":
        return EnergyVAD(config.start_threshold, config.stop_threshold)
    if config.vad_mode == "adaptive":
        return AdaptiveEnergyVAD(
            min_start_threshold=config.start_threshold,
            min_stop_threshold=config.stop_threshold,
            noise_multiplier=config.noise_multiplier,
            noise_update_alpha=config.noise_update_alpha,
            noise_update_max_ratio=config.noise_update_max_ratio,
        )
    if config.vad_mode == "silero":
        return SileroVAD(
            sample_rate=config.sample_rate,
            start_probability=config.silero_start_probability,
            stop_probability=config.silero_stop_probability,
        )
    raise ValueError(f"unknown VAD mode: {config.vad_mode}")


def build_audio_preprocessor(config: MicrophoneConfig) -> AudioPreprocessor:
    if config.denoise_mode == "off":
        return NoOpAudioPreprocessor()
    if config.denoise_mode == "spectral":
        return SpectralNoiseReducer(
            sample_rate=config.sample_rate,
            profile_samples=int(config.sample_rate * config.noise_profile_ms / 1000),
            strength=config.denoise_strength,
            min_gain=config.denoise_min_gain,
            debug=config.debug_audio,
        )
    raise ValueError(f"unknown denoise mode: {config.denoise_mode}")


def _smooth(previous: float, current: float, alpha: float) -> float:
    clamped_alpha = min(1.0, max(0.0, alpha))
    return previous * (1.0 - clamped_alpha) + current * clamped_alpha


def _flatten(samples: Iterable[float]) -> Iterator[float]:
    for sample in samples:
        if hasattr(sample, "__iter__") and not isinstance(sample, (str, bytes)):
            yield from _flatten(sample)
        else:
            yield float(sample)


def _load_faster_whisper_model_factory() -> Callable[..., Any]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "FasterWhisperTranscriber requires the optional 'faster-whisper' "
            "dependency. Install project dependencies before using --input mic."
        ) from exc
    return WhisperModel


def _load_parakeet_model_factory() -> Callable[..., Any]:
    _configure_nemo_logging()
    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as exc:
        raise RuntimeError(
            "ParakeetTranscriber could not import NVIDIA NeMo ASR. Install "
            "`nemo-toolkit[asr]` and ensure NeMo's dependencies are compatible. "
            f"Original import error: {exc}"
        ) from exc

    def from_pretrained_quiet(*args: Any, **kwargs: Any) -> Any:
        _configure_nemo_logging()
        with _suppress_noisy_asr_output():
            return ASRModel.from_pretrained(*args, **kwargs)

    return from_pretrained_quiet


def _configure_nemo_logging() -> None:
    os.environ.setdefault("NEMO_LOG_LEVEL", "ERROR")
    for logger_name in (
        "nemo",
        "nemo_logger",
        "lightning",
        "pytorch_lightning",
    ):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    try:
        from nemo.utils import logging as nemo_logging
    except Exception:
        return
    try:
        nemo_logging.set_verbosity(logging.ERROR)
        nemo_logging.remove_stream_handlers()
    except Exception:
        return


@contextlib.contextmanager
def _suppress_noisy_asr_output() -> Iterator[None]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _load_moonshine_mic_transcriber() -> Callable[..., Any]:
    try:
        from moonshine_voice import MicTranscriber
    except ImportError as exc:
        raise RuntimeError(
            "MoonshineMicASR requires the optional 'moonshine-voice' dependency. "
            "Install it before using --asr-provider moonshine."
        ) from exc
    return MicTranscriber


def _load_moonshine_model_resolver() -> Callable[..., tuple[str, Any]]:
    try:
        from moonshine_voice import get_model_for_language
    except ImportError as exc:
        raise RuntimeError(
            "MoonshineMicASR requires the optional 'moonshine-voice' dependency. "
            "Install it before using --asr-provider moonshine."
        ) from exc
    return get_model_for_language


def _load_sherpa_module() -> Any:
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError(
            "SherpaStreamingASR requires the optional 'sherpa-onnx' dependency. "
            "Install it before using --asr-provider sherpa. On macOS, if import "
            "fails with a missing libonnxruntime dylib, install a sherpa-onnx "
            "wheel/runtime combination with matching ONNX Runtime libraries."
        ) from exc
    return sherpa_onnx


def _load_sherpa_online_recognizer_factory() -> Callable[..., Any]:
    sherpa_onnx = _load_sherpa_module()
    return sherpa_onnx.OnlineRecognizer.from_transducer


def _sherpa_result_text(recognizer: Any, stream: Any) -> str:
    result = recognizer.get_result(stream)
    if isinstance(result, str):
        return result.strip()
    return str(getattr(result, "text", result)).strip()


def _moonshine_model_arch(model: str) -> Any:
    try:
        from moonshine_voice import ModelArch
    except ImportError as exc:
        raise RuntimeError(
            "MoonshineMicASR requires the optional 'moonshine-voice' dependency. "
            "Install it before using --asr-provider moonshine."
        ) from exc

    model_map = {
        "tiny": ModelArch.TINY,
        "base": ModelArch.BASE,
        "tiny-streaming": ModelArch.TINY_STREAMING,
        "base-streaming": ModelArch.BASE_STREAMING,
        "small-streaming": ModelArch.SMALL_STREAMING,
        "medium-streaming": ModelArch.MEDIUM_STREAMING,
    }
    try:
        return model_map[model]
    except KeyError as exc:
        choices = ", ".join(sorted(model_map))
        raise ValueError(f"unknown Moonshine model: {model}; choices: {choices}") from exc


def _format_moonshine_words(line: Any) -> str:
    words = getattr(line, "words", None) or []
    formatted = []
    for word in words:
        text = getattr(word, "word", "").strip()
        if not text:
            continue
        start = getattr(word, "start", None)
        end = getattr(word, "end", None)
        if start is None or end is None:
            formatted.append(text)
        else:
            formatted.append(f"{text}[{start:.2f}-{end:.2f}s]")
    return " ".join(formatted)


def _close_moonshine_mic(mic: Any) -> None:
    stream = getattr(mic, "_sd_stream", None)
    if stream is not None:
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
    mic.close()


def _to_float32_array(samples: tuple[float, ...]) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Microphone ASR requires the optional 'numpy' dependency. "
            "Install project dependencies before using microphone input."
        ) from exc
    return np.asarray(samples, dtype=np.float32)


def _load_silero_vad_model_factory() -> Callable[[], Any]:
    try:
        from silero_vad import load_silero_vad
    except ImportError as exc:
        raise RuntimeError(
            "Silero VAD requires the optional 'silero-vad' dependency. "
            "Install project dependencies before using --vad-mode silero."
        ) from exc
    return load_silero_vad


def _coerce_probability(output: Any) -> float:
    value = output
    if isinstance(value, list | tuple):
        if not value:
            return 0.0
        value = value[0]
    if hasattr(value, "item"):
        value = value.item()
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, probability))


def _write_temp_wav(utterance: AudioUtterance) -> str:
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    with wave.open(handle.name, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(utterance.sample_rate)
        wav.writeframes(_pcm16_bytes(utterance.samples))
    return handle.name


def _pcm16_bytes(samples: Iterable[float]) -> bytes:
    values = bytearray()
    for sample in _flatten(samples):
        clamped = max(-1.0, min(1.0, sample))
        int_sample = int(round(clamped * 32767))
        values.extend(int_sample.to_bytes(2, byteorder="little", signed=True))
    return bytes(values)


def _parakeet_result_text(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, list | tuple):
        if not result:
            return ""
        return _parakeet_result_text(result[0])
    text = getattr(result, "text", None)
    if isinstance(text, str):
        return text.strip()
    return str(result).strip()


def _load_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Audio preprocessing requires the optional 'numpy' dependency.") from exc
    return np


def _spectral_subtract(
    np: Any,
    audio: Any,
    noise: Any,
    strength: float,
    min_gain: float,
) -> Any:
    n_fft = 512
    hop = 128
    if len(audio) < n_fft or len(noise) < n_fft:
        return audio

    window = np.hanning(n_fft).astype(np.float32)
    noise_frames = _frames(np, noise, n_fft, hop)
    noise_spectrum = np.median(
        np.abs(np.fft.rfft(noise_frames * window, axis=1)),
        axis=0,
    )

    audio_frames = _frames(np, audio, n_fft, hop)
    spectrum = np.fft.rfft(audio_frames * window, axis=1)
    magnitude = np.abs(spectrum)
    phase = np.exp(1j * np.angle(spectrum))
    gain = 1.0 - strength * (noise_spectrum / (magnitude + 1e-6))
    gain = np.clip(gain, min_gain, 1.0)
    cleaned_spectrum = magnitude * gain * phase
    cleaned_frames = np.fft.irfft(cleaned_spectrum, n=n_fft, axis=1).astype(np.float32)
    return _overlap_add(np, cleaned_frames, len(audio), hop, window)


def _frames(np: Any, samples: Any, n_fft: int, hop: int) -> Any:
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))
    frame_count = 1 + math.ceil((len(samples) - n_fft) / hop)
    padded_length = (frame_count - 1) * hop + n_fft
    if padded_length > len(samples):
        samples = np.pad(samples, (0, padded_length - len(samples)))
    return np.stack(
        [samples[index * hop : index * hop + n_fft] for index in range(frame_count)]
    )


def _overlap_add(np: Any, frames: Any, output_length: int, hop: int, window: Any) -> Any:
    output = np.zeros((frames.shape[0] - 1) * hop + frames.shape[1], dtype=np.float32)
    weight = np.zeros_like(output)
    for index, frame in enumerate(frames):
        start = index * hop
        output[start : start + len(frame)] += frame * window
        weight[start : start + len(frame)] += window * window
    output = output / np.maximum(weight, 1e-6)
    return output[:output_length]


def _match_rms(np: Any, samples: Any, target_rms: float) -> Any:
    current = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
    if current <= 1e-6:
        return samples
    scaled = samples * min(4.0, target_rms / current)
    return np.clip(scaled, -1.0, 1.0)


def input_devices() -> list[dict[str, Any]]:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Listing devices requires the optional 'sounddevice' dependency."
        ) from exc

    devices = sd.query_devices()
    return [
        {
            "index": index,
            "name": device["name"],
            "max_input_channels": device["max_input_channels"],
            "default_samplerate": device["default_samplerate"],
        }
        for index, device in enumerate(devices)
        if int(device["max_input_channels"]) > 0
    ]


def print_input_devices(devices: Any | None = None) -> None:
    if devices is None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Listing devices requires the optional 'sounddevice' dependency."
            ) from exc
        devices = sd.query_devices()

    found = False
    for index, device in enumerate(devices):
        if int(device["max_input_channels"]) <= 0:
            continue
        found = True
        name = device["name"]
        channels = device["max_input_channels"]
        sample_rate = device["default_samplerate"]
        print(f"{index}: {name} inputs={channels} default_samplerate={sample_rate}")
    if not found:
        print("No input devices found.")


def probe_microphone(config: MicrophoneConfig, seconds: float = 5.0) -> None:
    started = time.monotonic()
    peak = 0.0
    blocks = 0
    print(
        "mic probe: speak now; "
        f"threshold start={config.start_threshold:.5f} stop={config.stop_threshold:.5f}"
    )
    for block in _sounddevice_blocks(config):
        level = rms(block)
        peak = max(peak, level)
        blocks += 1
        print(f"mic probe: rms={level:.5f} peak={peak:.5f}")
        if time.monotonic() - started >= seconds:
            break
    print(f"mic probe: blocks={blocks} peak={peak:.5f}")
