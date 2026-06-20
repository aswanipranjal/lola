import unittest

from lola.asr import (
    FasterWhisperTranscriber,
    MicrophoneASR,
    MoonshineMicASR,
    ParakeetTranscriber,
)
from lola.cli import (
    _parse_capture_sample_rate,
    _parse_device,
    build_asr,
    build_intent_parser,
    build_tool_executor,
    parse_args,
)
from lola.intent import OpenAIIntentParser
from lola.tools import PeekabooToolExecutor


class CliTest(unittest.TestCase):
    def test_parses_audio_debug_flags(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--debug-audio",
                "--mic-probe",
                "2",
                "--vad-mode",
                "adaptive",
                "--noise-multiplier",
                "6",
                "--denoise",
                "spectral",
                "--denoise-strength",
                "0.8",
                "--device",
                "0",
            ]
        )

        self.assertEqual(args.input, "mic")
        self.assertTrue(args.debug_audio)
        self.assertEqual(args.mic_probe, 2)
        self.assertEqual(args.vad_mode, "adaptive")
        self.assertEqual(args.noise_multiplier, 6)
        self.assertEqual(args.denoise, "spectral")
        self.assertEqual(args.denoise_strength, 0.8)
        self.assertEqual(args.device, "0")

    def test_coerces_numeric_device_to_index(self):
        self.assertEqual(_parse_device("0"), 0)
        self.assertEqual(_parse_device("2"), 2)
        self.assertEqual(_parse_device("MacBook Pro Microphone"), "MacBook Pro Microphone")
        self.assertIsNone(_parse_device(None))

    def test_parses_capture_sample_rate(self):
        self.assertIsNone(_parse_capture_sample_rate("auto"))
        self.assertIsNone(_parse_capture_sample_rate("native"))
        self.assertEqual(_parse_capture_sample_rate("48000"), 48_000)

    def test_parses_moonshine_streaming_flags(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "moonshine",
                "--moonshine-language",
                "en",
                "--moonshine-model",
                "tiny-streaming",
                "--moonshine-update-interval",
                "0.2",
                "--moonshine-word-timestamps",
                "--stream-segments",
            ]
        )

        self.assertEqual(args.asr_provider, "moonshine")
        self.assertEqual(args.moonshine_language, "en")
        self.assertEqual(args.moonshine_model, "tiny-streaming")
        self.assertEqual(args.moonshine_update_interval, 0.2)
        self.assertTrue(args.moonshine_word_timestamps)
        self.assertTrue(args.stream_segments)

    def test_builds_faster_whisper_mic_asr_with_model_vad_enabled(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "faster-whisper",
                "--model",
                "base",
                "--model-device",
                "cpu",
                "--compute-type",
                "int8",
                "--beam-size",
                "1",
                "--language",
                "en",
                "--device",
                "0",
            ]
        )

        asr = build_asr(args)

        self.assertIsInstance(asr, MicrophoneASR)
        self.assertIsInstance(asr._transcriber, FasterWhisperTranscriber)
        self.assertEqual(asr._config.device, 0)
        self.assertIsNone(asr._config.capture_sample_rate)
        self.assertEqual(asr._transcriber._config.model_size, "base")
        self.assertEqual(asr._transcriber._config.device, "cpu")
        self.assertEqual(asr._transcriber._config.compute_type, "int8")
        self.assertEqual(asr._transcriber._config.beam_size, 1)
        self.assertEqual(asr._transcriber._config.language, "en")
        self.assertTrue(asr._transcriber._config.vad_filter)

    def test_can_disable_faster_whisper_model_vad(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "faster-whisper",
                "--disable-model-vad",
            ]
        )

        asr = build_asr(args)

        self.assertIsInstance(asr, MicrophoneASR)
        self.assertIsInstance(asr._transcriber, FasterWhisperTranscriber)
        self.assertFalse(asr._transcriber._config.vad_filter)

    def test_builds_mic_asr_with_explicit_capture_sample_rate(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "faster-whisper",
                "--capture-sample-rate",
                "48000",
            ]
        )

        asr = build_asr(args)

        self.assertIsInstance(asr, MicrophoneASR)
        self.assertEqual(asr._config.sample_rate, 16_000)
        self.assertEqual(asr._config.capture_sample_rate, 48_000)

    def test_builds_moonshine_streaming_mic_asr(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "moonshine",
                "--moonshine-language",
                "en",
                "--moonshine-model",
                "small-streaming",
                "--moonshine-update-interval",
                "0.2",
                "--moonshine-word-timestamps",
                "--stream-segments",
                "--debug-audio",
                "--device",
                "0",
            ]
        )

        asr = build_asr(args)

        self.assertIsInstance(asr, MoonshineMicASR)
        self.assertEqual(asr._config.language, "en")
        self.assertEqual(asr._config.model, "small-streaming")
        self.assertEqual(asr._config.update_interval, 0.2)
        self.assertEqual(asr._config.device, 0)
        self.assertTrue(asr._config.debug_audio)
        self.assertTrue(asr._config.print_stream)
        self.assertTrue(asr._config.word_timestamps)

    def test_builds_parakeet_mic_asr(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "parakeet",
                "--parakeet-model",
                "nvidia/parakeet-test",
                "--parakeet-device",
                "cpu",
                "--parakeet-batch-size",
                "2",
                "--language",
                "en",
                "--device",
                "0",
            ]
        )

        asr = build_asr(args)

        self.assertIsInstance(asr, MicrophoneASR)
        self.assertIsInstance(asr._transcriber, ParakeetTranscriber)
        self.assertEqual(asr._config.device, 0)
        self.assertEqual(asr._transcriber._config.model_name, "nvidia/parakeet-test")
        self.assertEqual(asr._transcriber._config.device, "cpu")
        self.assertEqual(asr._transcriber._config.batch_size, 2)
        self.assertEqual(asr._transcriber._config.language, "en")

    def test_parses_sherpa_flags(self):
        args = parse_args(
            [
                "--input",
                "mic",
                "--asr-provider",
                "sherpa",
                "--sherpa-tokens",
                "tokens.txt",
                "--sherpa-encoder",
                "encoder.onnx",
                "--sherpa-decoder",
                "decoder.onnx",
                "--sherpa-joiner",
                "joiner.onnx",
                "--sherpa-provider",
                "coreml",
                "--sherpa-num-threads",
                "4",
                "--sherpa-decoding-method",
                "modified_beam_search",
                "--sherpa-max-active-paths",
                "8",
                "--sherpa-endpoint-silence",
                "0.8",
                "--sherpa-vad-model",
                "silero_vad.onnx",
                "--stream-segments",
            ]
        )

        self.assertEqual(args.asr_provider, "sherpa")
        self.assertEqual(args.sherpa_tokens, "tokens.txt")
        self.assertEqual(args.sherpa_encoder, "encoder.onnx")
        self.assertEqual(args.sherpa_decoder, "decoder.onnx")
        self.assertEqual(args.sherpa_joiner, "joiner.onnx")
        self.assertEqual(args.sherpa_provider, "coreml")
        self.assertEqual(args.sherpa_num_threads, 4)
        self.assertEqual(args.sherpa_decoding_method, "modified_beam_search")
        self.assertEqual(args.sherpa_max_active_paths, 8)
        self.assertEqual(args.sherpa_endpoint_silence, 0.8)
        self.assertEqual(args.sherpa_vad_model, "silero_vad.onnx")
        self.assertTrue(args.stream_segments)

    def test_parses_ollama_intent_flags(self):
        args = parse_args(
            [
                "--intent-provider",
                "ollama",
                "--intent-require-wake",
                "--ollama-model",
                "qwen2.5:3b",
                "--ollama-host",
                "http://127.0.0.1:11434",
                "--ollama-timeout",
                "3",
                "--debug-intent",
            ]
        )

        self.assertEqual(args.intent_provider, "ollama")
        self.assertTrue(args.intent_require_wake)
        self.assertEqual(args.ollama_model, "qwen2.5:3b")
        self.assertEqual(args.ollama_host, "http://127.0.0.1:11434")
        self.assertEqual(args.ollama_timeout, 3)
        self.assertTrue(args.debug_intent)

    def test_parses_openai_intent_flags(self):
        args = parse_args(
            [
                "--intent-provider",
                "openai",
                "--intent-require-wake",
                "--openai-model",
                "gpt-4.1",
                "--openai-base-url",
                "https://example.test/v1",
                "--openai-timeout",
                "12",
                "--openai-temperature",
                "0",
                "--openai-api-key-env",
                "LOLA_OPENAI_KEY",
                "--debug-intent",
            ]
        )

        self.assertEqual(args.intent_provider, "openai")
        self.assertTrue(args.intent_require_wake)
        self.assertEqual(args.openai_model, "gpt-4.1")
        self.assertEqual(args.openai_base_url, "https://example.test/v1")
        self.assertEqual(args.openai_timeout, 12)
        self.assertEqual(args.openai_temperature, 0)
        self.assertEqual(args.openai_api_key_env, "LOLA_OPENAI_KEY")
        self.assertTrue(args.debug_intent)

    def test_builds_openai_intent_parser(self):
        args = parse_args(
            [
                "--intent-provider",
                "openai",
                "--openai-model",
                "gpt-4.1",
                "--openai-api-key-env",
                "LOLA_OPENAI_KEY",
            ]
        )

        parser = build_intent_parser(args)

        self.assertIsInstance(parser, OpenAIIntentParser)
        self.assertEqual(parser._config.model, "gpt-4.1")
        self.assertEqual(parser._config.api_key_env, "LOLA_OPENAI_KEY")

    def test_ollama_timeout_default_is_long_enough_for_local_14b(self):
        args = parse_args([])

        self.assertEqual(args.ollama_timeout, 30.0)

    def test_ollama_intent_provider_is_default(self):
        args = parse_args([])

        self.assertEqual(args.intent_provider, "ollama")
        self.assertFalse(args.intent_require_wake)

    def test_builds_peekaboo_tool_executor(self):
        args = parse_args(["--tools", "peekaboo"])

        self.assertIsInstance(build_tool_executor(args), PeekabooToolExecutor)

    def test_parses_agent_max_steps(self):
        args = parse_args(["--agent-max-steps", "6"])

        self.assertEqual(args.agent_max_steps, 6)


if __name__ == "__main__":
    unittest.main()
