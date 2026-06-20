import contextlib
import io
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lola.asr import (
    AdaptiveEnergyVAD,
    FasterWhisperConfig,
    FasterWhisperTranscriber,
    FixedTranscriptTranscriber,
    _MoonshineEventSink,
    MicrophoneASR,
    MicrophoneConfig,
    ParakeetConfig,
    ParakeetTranscriber,
    SherpaConfig,
    SherpaStreamingASR,
    SileroVAD,
    SpectralNoiseReducer,
    UtteranceSegmenter,
    _resolve_capture_sample_rate,
    _resample_linear,
)
from lola.events import AudioUtterance


class UtteranceSegmenterTest(unittest.TestCase):
    def test_emits_utterance_after_silence(self):
        config = MicrophoneConfig(
            sample_rate=1_000,
            block_ms=100,
            start_threshold=0.05,
            stop_threshold=0.03,
            start_confirm_ms=100,
            silence_ms=200,
            min_speech_ms=100,
        )
        segmenter = UtteranceSegmenter(config)

        blocks = [
            [0.0] * 100,
            [0.1] * 100,
            [0.1] * 100,
            [0.0] * 100,
            [0.0] * 100,
        ]
        utterances = [segmenter.accept(block) for block in blocks]

        emitted = [utterance for utterance in utterances if utterance is not None]
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].sample_rate, 1_000)
        self.assertEqual(len(emitted[0].samples), 400)

    def test_adaptive_vad_ignores_noise_floor_then_starts_on_near_speech(self):
        vad = AdaptiveEnergyVAD(
            min_start_threshold=0.015,
            min_stop_threshold=0.010,
            noise_multiplier=5.0,
            noise_update_alpha=0.25,
        )

        for _ in range(5):
            decision = vad.analyze([0.004] * 100, recording=False)
            self.assertFalse(decision.is_start)

        background = vad.analyze([0.012] * 100, recording=False)
        near_speech = vad.analyze([0.050] * 100, recording=False)

        self.assertFalse(background.is_start)
        self.assertTrue(near_speech.is_start)
        self.assertIsNotNone(near_speech.noise_floor)

    def test_adaptive_vad_does_not_learn_loud_outliers_as_noise(self):
        vad = AdaptiveEnergyVAD(
            min_start_threshold=0.050,
            min_stop_threshold=0.030,
            noise_multiplier=10.0,
            noise_update_alpha=0.5,
            noise_update_max_ratio=2.5,
        )

        baseline = vad.analyze([0.007] * 100, recording=False)
        outlier = vad.analyze([0.055] * 100, recording=False)
        speech = vad.analyze([0.082] * 100, recording=False)

        self.assertFalse(baseline.is_start)
        self.assertFalse(outlier.is_start)
        self.assertLess(outlier.start_threshold, 0.080)
        self.assertTrue(speech.is_start)

    def test_silero_vad_uses_speech_probability(self):
        model = FakeSileroModel([0.20, 0.70, 0.40])
        vad = SileroVAD(
            sample_rate=16_000,
            start_probability=0.50,
            stop_probability=0.35,
            model_factory=lambda: model,
        )

        silence = vad.analyze([0.0] * 480, recording=False)
        speech_start = vad.analyze([0.1] * 480, recording=False)
        speech_continue = vad.analyze([0.03] * 480, recording=True)

        self.assertFalse(silence.is_start)
        self.assertFalse(silence.is_speech)
        self.assertTrue(speech_start.is_start)
        self.assertTrue(speech_start.is_speech)
        self.assertFalse(speech_continue.is_start)
        self.assertTrue(speech_continue.is_speech)
        self.assertEqual(model.sample_rates, [16_000, 16_000, 16_000])
        self.assertEqual(model.window_lengths, [512, 512, 512])


class MicrophoneASRTest(unittest.TestCase):
    def test_transcribes_emitted_utterances(self):
        config = MicrophoneConfig(
            sample_rate=1_000,
            block_ms=100,
            start_threshold=0.05,
            stop_threshold=0.03,
            start_confirm_ms=100,
            silence_ms=100,
            min_speech_ms=100,
            vad_mode="fixed",
        )

        def blocks():
            yield [0.1] * 100
            yield [0.0] * 100

        asr = MicrophoneASR(
            transcriber=FixedTranscriptTranscriber("lola open safari"),
            config=config,
            audio_blocks=blocks,
        )

        segments = list(asr.listen())

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "lola open safari")

    def test_requires_sustained_start_before_recording(self):
        config = MicrophoneConfig(
            sample_rate=1_000,
            block_ms=30,
            start_threshold=0.05,
            stop_threshold=0.03,
            start_confirm_ms=90,
            silence_ms=60,
            min_speech_ms=30,
            vad_mode="fixed",
        )
        segmenter = UtteranceSegmenter(config)

        self.assertIsNone(segmenter.accept([0.1] * 30))
        self.assertIsNone(segmenter.accept([0.0] * 30))
        self.assertIsNone(segmenter.accept([0.0] * 30))
        self.assertIsNone(segmenter.accept([0.1] * 30))
        self.assertIsNone(segmenter.accept([0.1] * 30))
        self.assertIsNone(segmenter.accept([0.1] * 30))
        self.assertIsNone(segmenter.accept([0.0] * 30))
        utterance = segmenter.accept([0.0] * 30)

        self.assertIsNotNone(utterance)
        assert utterance is not None
        self.assertEqual(len(utterance.samples), 150)

    def test_start_confirmation_tolerates_short_speech_valley(self):
        config = MicrophoneConfig(
            sample_rate=1_000,
            block_ms=30,
            start_threshold=0.08,
            stop_threshold=0.03,
            start_confirm_ms=90,
            silence_ms=60,
            min_speech_ms=30,
            vad_mode="fixed",
        )
        segmenter = UtteranceSegmenter(config)

        self.assertIsNone(segmenter.accept([0.1] * 30))
        self.assertIsNone(segmenter.accept([0.04] * 30))
        self.assertIsNone(segmenter.accept([0.0] * 30))
        self.assertIsNone(segmenter.accept([0.04] * 30))
        self.assertIsNone(segmenter.accept([0.0] * 30))
        utterance = segmenter.accept([0.0] * 30)

        self.assertIsNotNone(utterance)
        assert utterance is not None
        self.assertEqual(len(utterance.samples), 180)

    def test_resamples_capture_blocks_to_processing_rate(self):
        samples = tuple(float(index) for index in range(12))

        resampled = _resample_linear(samples, source_rate=48_000, target_rate=16_000)

        self.assertEqual(resampled, (0.0, 3.0, 6.0, 9.0))

    def test_resolves_native_capture_sample_rate_from_device_default(self):
        class FakeSoundDevice:
            def query_devices(self, device, kind):
                self.request = (device, kind)
                return {"default_samplerate": 48_000.0}

        sd = FakeSoundDevice()

        sample_rate = _resolve_capture_sample_rate(
            sd,
            MicrophoneConfig(sample_rate=16_000, device=2),
        )

        self.assertEqual(sample_rate, 48_000)
        self.assertEqual(sd.request, (2, "input"))


class SpectralNoiseReducerTest(unittest.TestCase):
    def test_process_preserves_duration(self):
        reducer = SpectralNoiseReducer(
            sample_rate=16_000,
            profile_samples=1_600,
            strength=1.0,
            min_gain=0.2,
        )
        reducer.observe_noise([0.01, -0.01] * 800)
        utterance = AudioUtterance(samples=tuple([0.05, -0.05] * 1_000), sample_rate=16_000)

        cleaned = reducer.process(utterance)

        self.assertEqual(cleaned.sample_rate, utterance.sample_rate)
        self.assertEqual(len(cleaned.samples), len(utterance.samples))


class FasterWhisperTranscriberTest(unittest.TestCase):
    def test_transcribes_with_fake_model(self):
        model = FakeWhisperModel()

        with patch("lola.asr._to_float32_array", lambda samples: list(samples)):
            transcriber = FasterWhisperTranscriber(
                FasterWhisperConfig(model_size="base", device="cpu", compute_type="int8"),
                model_factory=lambda *args, **kwargs: model,
            )
            segment = transcriber.transcribe(
                AudioUtterance(samples=(0.1, 0.2, 0.3), sample_rate=16_000)
            )

        self.assertIsNotNone(segment)
        assert segment is not None
        self.assertEqual(segment.text, "lola open safari")
        self.assertEqual(segment.language, "en")
        self.assertEqual(segment.confidence, 0.91)
        self.assertEqual(model.audio, [0.1, 0.2, 0.3])
        self.assertEqual(model.kwargs["beam_size"], 1)
        self.assertIsNone(model.kwargs["language"])
        self.assertTrue(model.kwargs["vad_filter"])


class ParakeetTranscriberTest(unittest.TestCase):
    def test_transcribes_with_fake_model(self):
        model = FakeParakeetModel()
        transcriber = ParakeetTranscriber(
            ParakeetConfig(model_name="nvidia/parakeet-test", device="cpu", language="en"),
            model_factory=model,
        )

        segment = transcriber.transcribe(
            AudioUtterance(samples=(0.1, -0.2, 0.3), sample_rate=16_000)
        )

        self.assertIsNotNone(segment)
        assert segment is not None
        self.assertEqual(segment.text, "open brave browser")
        self.assertEqual(segment.language, "en")
        self.assertEqual(model.model_name, "nvidia/parakeet-test")
        self.assertEqual(model.device, "cpu")
        self.assertEqual(model.batch_size, 1)
        self.assertTrue(model.wav_seen)

    def test_suppresses_noisy_nemo_output(self):
        model = FakeNoisyParakeetModel()
        transcriber = ParakeetTranscriber(
            ParakeetConfig(model_name="nvidia/parakeet-test", device="cpu", language="en"),
            model_factory=model,
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            segment = transcriber.transcribe(
                AudioUtterance(samples=(0.1, -0.2, 0.3), sample_rate=16_000)
            )

        self.assertIsNotNone(segment)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")


class MoonshineEventSinkTest(unittest.TestCase):
    def test_logs_partial_and_emits_completed_segments(self):
        event_queue = FakeQueue()
        logs = []
        sink = _MoonshineEventSink(
            event_queue=event_queue,
            language="en",
            print_stream=True,
            print_words=True,
            log=logs.append,
        )

        sink(fake_moonshine_event("LineTextChanged", FakeMoonshineLine("hey lola")))
        sink(
            fake_moonshine_event(
                "LineCompleted",
                FakeMoonshineLine(
                    "hey lola open safari",
                    words=[FakeMoonshineWord("hey", 0.0, 0.2)],
                ),
            )
        )

        self.assertEqual(len(event_queue.items), 1)
        self.assertEqual(event_queue.items[0].text, "hey lola open safari")
        self.assertEqual(event_queue.items[0].language, "en")
        self.assertTrue(event_queue.items[0].final)
        self.assertIn("moonshine: partial", logs[0])
        self.assertIn("moonshine: final", logs[1])
        self.assertEqual(logs[2], "moonshine: words hey[0.00-0.20s]")


class SherpaStreamingASRTest(unittest.TestCase):
    def test_emits_final_segment_after_endpoint(self):
        with TemporaryDirectory() as tmpdir:
            paths = _make_sherpa_model_files(tmpdir)
            fake_recognizer = FakeSherpaRecognizer(
                results=["open", "open brave browser"],
                endpoints=[False, True],
            )
            factory_calls = []
            logs = []

            def recognizer_factory(**kwargs):
                factory_calls.append(kwargs)
                return fake_recognizer

            def blocks():
                yield [0.1, 0.2]
                yield [0.2, 0.3]

            asr = SherpaStreamingASR(
                SherpaConfig(
                    **paths,
                    language="en",
                    sample_rate=16_000,
                    block_size=2,
                    print_stream=True,
                ),
                recognizer_factory=recognizer_factory,
                audio_blocks=blocks,
                log=logs.append,
            )

            segments = list(asr.listen())

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "open brave browser")
        self.assertEqual(segments[0].language, "en")
        self.assertEqual(factory_calls[0]["sample_rate"], 16_000)
        self.assertTrue(factory_calls[0]["enable_endpoint_detection"])
        self.assertIn("sherpa: partial", logs[0])
        self.assertIn("sherpa: final", logs[-1])
        self.assertTrue(fake_recognizer.reset_called)


class FakeWhisperModel:
    def __init__(self) -> None:
        self.audio = None
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio
        self.kwargs = kwargs
        return iter([FakeSegment(" lola open safari ")]), FakeInfo("en", 0.91)


class FakeParakeetModel:
    def __init__(self) -> None:
        self.model_name = None
        self.device = None
        self.batch_size = None
        self.wav_seen = False

    def __call__(self, model_name):
        self.model_name = model_name
        return self

    def to(self, device):
        self.device = device

    def transcribe(self, audio, batch_size=1):
        self.batch_size = batch_size
        self.wav_seen = Path(audio[0]).is_file()
        return [FakeParakeetResult(" open brave browser ")]


class FakeNoisyParakeetModel(FakeParakeetModel):
    def transcribe(self, audio, batch_size=1):
        print("[NeMo W 2026-06-21 04:33:53 dataloader:826] noisy warning")
        print("Transcribing: 1it [00:00,  2.42it/s]", file=sys.stderr)
        return super().transcribe(audio, batch_size=batch_size)


class FakeSileroModel:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = list(probabilities)
        self.sample_rates: list[int] = []
        self.window_lengths: list[int] = []

    def __call__(self, tensor, sample_rate: int) -> float:
        self.sample_rates.append(sample_rate)
        self.window_lengths.append(len(tensor))
        if not self._probabilities:
            return 0.0
        return self._probabilities.pop(0)


@dataclass(frozen=True)
class FakeSegment:
    text: str


@dataclass(frozen=True)
class FakeParakeetResult:
    text: str


@dataclass(frozen=True)
class FakeInfo:
    language: str
    language_probability: float


class FakeQueue:
    def __init__(self) -> None:
        self.items = []

    def put(self, item) -> None:
        self.items.append(item)


def _make_sherpa_model_files(tmpdir: str) -> dict[str, str]:
    paths = {}
    for name in ("tokens", "encoder", "decoder", "joiner"):
        path = Path(tmpdir) / f"{name}.onnx"
        if name == "tokens":
            path = Path(tmpdir) / "tokens.txt"
        path.write_text("fake", encoding="utf-8")
        paths[name] = str(path)
    return paths


class FakeSherpaRecognizer:
    def __init__(self, results: list[str], endpoints: list[bool]) -> None:
        self._results = results
        self._endpoints = endpoints
        self.reset_called = False

    def create_stream(self):
        return FakeSherpaStream()

    def is_ready(self, stream) -> bool:
        return stream.pending_decode

    def decode_stream(self, stream) -> None:
        stream.pending_decode = False

    def get_result(self, stream) -> str:
        index = min(max(stream.accepts - 1, 0), len(self._results) - 1)
        return self._results[index]

    def is_endpoint(self, stream) -> bool:
        index = min(max(stream.accepts - 1, 0), len(self._endpoints) - 1)
        return self._endpoints[index]

    def reset(self, stream) -> bool:
        self.reset_called = True
        return True


class FakeSherpaStream:
    def __init__(self) -> None:
        self.accepts = 0
        self.pending_decode = False
        self.finished = False

    def accept_waveform(self, sample_rate, samples) -> None:
        self.accepts += 1
        self.pending_decode = True
        self.sample_rate = sample_rate
        self.samples = samples

    def input_finished(self) -> None:
        self.finished = True


def fake_moonshine_event(name: str, line):
    event = type(name, (), {})()
    event.line = line
    return event


class FakeMoonshineLine:
    def __init__(self, text: str, words=None) -> None:
        self.text = text
        self.line_id = 123
        self.last_transcription_latency_ms = 42
        self.words = words or []


@dataclass(frozen=True)
class FakeMoonshineWord:
    word: str
    start: float
    end: float


if __name__ == "__main__":
    unittest.main()
