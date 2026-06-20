"""Command-line entry point for Lola."""

from __future__ import annotations

import argparse

from .asr import (
    ConsoleASR,
    FasterWhisperConfig,
    FasterWhisperTranscriber,
    FixedTranscriptTranscriber,
    MoonshineConfig,
    MoonshineMicASR,
    MicrophoneASR,
    MicrophoneConfig,
    ParakeetConfig,
    ParakeetTranscriber,
    SherpaConfig,
    SherpaStreamingASR,
    print_input_devices,
    probe_microphone,
)
from .intent import (
    OllamaIntentConfig,
    OllamaIntentParser,
    OpenAIIntentConfig,
    OpenAIIntentParser,
)
from .pipeline import VoiceAgent
from .tools import AppleScriptToolExecutor, DryRunToolExecutor, PeekabooToolExecutor


def main() -> None:
    args = parse_args()
    if args.list_devices:
        print_input_devices()
        return
    if args.mic_probe is not None:
        probe_microphone(build_microphone_config(args), seconds=args.mic_probe)
        return

    tools = build_tool_executor(args)
    agent = VoiceAgent(
        asr=build_asr(args),
        parser=build_intent_parser(args),
        tools=tools,
        agent_max_steps=args.agent_max_steps,
    )
    agent.run()


def build_tool_executor(args: argparse.Namespace):
    if args.tools == "applescript":
        return AppleScriptToolExecutor()
    if args.tools == "peekaboo":
        return PeekabooToolExecutor()
    return DryRunToolExecutor()


def build_intent_parser(args: argparse.Namespace):
    if args.intent_provider == "openai":
        return OpenAIIntentParser(
            config=OpenAIIntentConfig(
                model=args.openai_model,
                base_url=args.openai_base_url,
                timeout_seconds=args.openai_timeout,
                temperature=args.openai_temperature,
                require_wake_word=args.intent_require_wake,
                api_key_env=args.openai_api_key_env,
            ),
            log=print if args.debug_intent else None,
        )
    return OllamaIntentParser(
        config=OllamaIntentConfig(
            model=args.ollama_model,
            host=args.ollama_host,
            timeout_seconds=args.ollama_timeout,
            require_wake_word=args.intent_require_wake,
        ),
        log=print if args.debug_intent else None,
    )


def build_asr(args: argparse.Namespace):
    if args.input == "console":
        return ConsoleASR()

    config = build_microphone_config(args)
    if args.mock_transcript:
        transcriber = FixedTranscriptTranscriber(args.mock_transcript)
    elif args.asr_provider == "moonshine":
        return MoonshineMicASR(
            MoonshineConfig(
                language=args.moonshine_language or args.language or "en",
                model=args.moonshine_model,
                update_interval=args.moonshine_update_interval,
                sample_rate=args.sample_rate,
                block_size=config.block_size,
                device=config.device,
                debug_audio=args.debug_audio,
                print_stream=args.stream_segments,
                word_timestamps=args.moonshine_word_timestamps,
            )
        )
    elif args.asr_provider == "sherpa":
        return SherpaStreamingASR(
            SherpaConfig(
                tokens=args.sherpa_tokens,
                encoder=args.sherpa_encoder,
                decoder=args.sherpa_decoder,
                joiner=args.sherpa_joiner,
                language=args.language or "en",
                sample_rate=args.sample_rate,
                block_size=config.block_size,
                device=config.device,
                provider=args.sherpa_provider,
                num_threads=args.sherpa_num_threads,
                decoding_method=args.sherpa_decoding_method,
                max_active_paths=args.sherpa_max_active_paths,
                endpoint_silence=args.sherpa_endpoint_silence,
                endpoint_rule1_silence=args.sherpa_endpoint_rule1_silence,
                endpoint_max_utterance=args.sherpa_endpoint_max_utterance,
                hotwords_file=args.sherpa_hotwords_file or "",
                hotwords_score=args.sherpa_hotwords_score,
                blank_penalty=args.sherpa_blank_penalty,
                vad_model=args.sherpa_vad_model,
                vad_buffer_seconds=args.sherpa_vad_buffer_seconds,
                debug_audio=args.debug_audio,
                print_stream=args.stream_segments,
            )
        )
    elif args.asr_provider == "parakeet":
        transcriber = ParakeetTranscriber(
            ParakeetConfig(
                model_name=args.parakeet_model,
                device=args.parakeet_device,
                batch_size=args.parakeet_batch_size,
                language=args.language or "en",
            )
        )
    else:
        transcriber = FasterWhisperTranscriber(
            FasterWhisperConfig(
                model_size=args.model,
                device=args.model_device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                language=args.language,
                vad_filter=not args.disable_model_vad,
            )
        )
    return MicrophoneASR(transcriber=transcriber, config=config)


def build_microphone_config(args: argparse.Namespace) -> MicrophoneConfig:
    return MicrophoneConfig(
        sample_rate=args.sample_rate,
        capture_sample_rate=_parse_capture_sample_rate(args.capture_sample_rate),
        block_ms=args.block_ms,
        start_threshold=args.start_threshold,
        stop_threshold=args.stop_threshold,
        silence_ms=args.silence_ms,
        min_speech_ms=args.min_speech_ms,
        max_utterance_ms=args.max_utterance_ms,
        device=_parse_device(args.device),
        debug_audio=args.debug_audio,
        vad_mode=args.vad_mode,
        noise_multiplier=args.noise_multiplier,
        noise_update_alpha=args.noise_update_alpha,
        denoise_mode=args.denoise,
        denoise_strength=args.denoise_strength,
        denoise_min_gain=args.denoise_min_gain,
        noise_profile_ms=args.noise_profile_ms,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-first voice agent prototype.")
    parser.add_argument(
        "--input",
        choices=("console", "mic"),
        default="console",
        help="Input backend.",
    )
    parser.add_argument(
        "--tools",
        choices=("dry-run", "applescript", "peekaboo"),
        default="dry-run",
        help="Tool execution backend.",
    )
    parser.add_argument(
        "--agent-max-steps",
        type=int,
        default=1,
        help="Maximum observe-act planner iterations per transcript.",
    )
    parser.add_argument(
        "--mock-transcript",
        help="Use a fixed transcript for every microphone utterance instead of running ASR.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphone input devices and exit.",
    )
    parser.add_argument(
        "--mic-probe",
        type=float,
        metavar="SECONDS",
        help="Print live microphone RMS levels for a few seconds and exit.",
    )
    parser.add_argument(
        "--debug-audio",
        action="store_true",
        help="Print audio levels, VAD transitions, and ASR transcript events.",
    )
    parser.add_argument(
        "--intent-provider",
        choices=("ollama", "openai"),
        default="ollama",
        help="Intent recognition backend. Rule-based tool calling is disabled.",
    )
    parser.add_argument(
        "--intent-require-wake",
        action="store_true",
        help="Require a wake prefix before Ollama intent recognition.",
    )
    parser.add_argument(
        "--ollama-model",
        default="llama3.2:3b",
        help="Local Ollama model used by --intent-provider ollama.",
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Ollama API host.",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for an Ollama intent response before reporting unknown command.",
    )
    parser.add_argument(
        "--openai-model",
        default="gpt-4.1-mini",
        help="OpenAI model used by --intent-provider openai.",
    )
    parser.add_argument(
        "--openai-base-url",
        default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--openai-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for an OpenAI intent response before reporting unknown command.",
    )
    parser.add_argument(
        "--openai-temperature",
        type=float,
        help="Optional OpenAI sampling temperature. Omit to use the model default.",
    )
    parser.add_argument(
        "--openai-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the OpenAI API key.",
    )
    parser.add_argument(
        "--debug-intent",
        action="store_true",
        help="Print intent parser debug messages.",
    )
    parser.add_argument(
        "--asr-provider",
        choices=("faster-whisper", "moonshine", "sherpa", "parakeet"),
        default="faster-whisper",
        help="ASR provider for --input mic.",
    )
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--block-ms", type=int, default=30)
    parser.add_argument("--start-threshold", type=float, default=0.015)
    parser.add_argument("--stop-threshold", type=float, default=0.010)
    parser.add_argument(
        "--vad-mode",
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="Voice activity detection strategy.",
    )
    parser.add_argument(
        "--noise-multiplier",
        type=float,
        default=5.0,
        help="Adaptive VAD start threshold multiplier over idle noise floor.",
    )
    parser.add_argument(
        "--noise-update-alpha",
        type=float,
        default=0.05,
        help="Adaptive VAD noise-floor smoothing factor.",
    )
    parser.add_argument(
        "--denoise",
        choices=("off", "spectral"),
        default="off",
        help="Pre-ASR audio cleanup mode.",
    )
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=1.0,
        help="Spectral denoise subtraction strength.",
    )
    parser.add_argument(
        "--denoise-min-gain",
        type=float,
        default=0.15,
        help="Minimum spectral gain; higher values preserve more original audio.",
    )
    parser.add_argument(
        "--noise-profile-ms",
        type=int,
        default=1_000,
        help="Idle noise history used by spectral denoise.",
    )
    parser.add_argument("--silence-ms", type=int, default=700)
    parser.add_argument("--min-speech-ms", type=int, default=250)
    parser.add_argument("--max-utterance-ms", type=int, default=12_000)
    parser.add_argument("--device", help="sounddevice input device index or name.")
    parser.add_argument(
        "--capture-sample-rate",
        default="auto",
        help=(
            "Input device sample rate. Use 'auto' to open the selected device at "
            "its default/native rate and resample to --sample-rate for ASR."
        ),
    )
    parser.add_argument("--model", default="base", help="faster-whisper model size or path.")
    parser.add_argument("--model-device", default="cpu", help="faster-whisper device.")
    parser.add_argument("--compute-type", default="int8", help="faster-whisper compute type.")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument(
        "--language",
        help="Optional language code. Omit for faster-whisper language detection.",
    )
    parser.add_argument(
        "--disable-model-vad",
        action="store_true",
        help="Disable faster-whisper's internal VAD filter.",
    )
    parser.add_argument(
        "--moonshine-language",
        default="en",
        help="Moonshine STT language code. Defaults to English.",
    )
    parser.add_argument(
        "--moonshine-model",
        choices=(
            "tiny",
            "base",
            "tiny-streaming",
            "base-streaming",
            "small-streaming",
            "medium-streaming",
        ),
        default="small-streaming",
        help="Moonshine model architecture.",
    )
    parser.add_argument(
        "--moonshine-update-interval",
        type=float,
        default=0.25,
        help="Seconds of streamed audio between Moonshine transcript updates.",
    )
    parser.add_argument(
        "--moonshine-word-timestamps",
        action="store_true",
        help="Ask Moonshine for word timings and print them with stream segments.",
    )
    parser.add_argument(
        "--stream-segments",
        action="store_true",
        help="Print streaming ASR partial/final transcript segments.",
    )
    parser.add_argument(
        "--parakeet-model",
        default="nvidia/parakeet-tdt_ctc-110m",
        help="NVIDIA NeMo Parakeet model name or local model path.",
    )
    parser.add_argument(
        "--parakeet-device",
        help="Optional torch device for Parakeet, for example cpu, cuda, or mps.",
    )
    parser.add_argument(
        "--parakeet-batch-size",
        type=int,
        default=1,
        help="Batch size for Parakeet utterance transcription.",
    )
    parser.add_argument("--sherpa-tokens", help="Path to Sherpa tokens.txt.")
    parser.add_argument("--sherpa-encoder", help="Path to Sherpa encoder ONNX model.")
    parser.add_argument("--sherpa-decoder", help="Path to Sherpa decoder ONNX model.")
    parser.add_argument("--sherpa-joiner", help="Path to Sherpa joiner ONNX model.")
    parser.add_argument(
        "--sherpa-provider",
        choices=("cpu", "cuda", "coreml"),
        default="cpu",
        help="Sherpa ONNX Runtime execution provider.",
    )
    parser.add_argument(
        "--sherpa-num-threads",
        type=int,
        default=2,
        help="Sherpa neural network compute threads.",
    )
    parser.add_argument(
        "--sherpa-decoding-method",
        choices=("greedy_search", "modified_beam_search"),
        default="greedy_search",
        help="Sherpa decoding method.",
    )
    parser.add_argument(
        "--sherpa-max-active-paths",
        type=int,
        default=4,
        help="Sherpa active paths for modified_beam_search.",
    )
    parser.add_argument(
        "--sherpa-endpoint-silence",
        type=float,
        default=1.2,
        help="Sherpa endpoint trailing silence after non-silence, in seconds.",
    )
    parser.add_argument(
        "--sherpa-endpoint-rule1-silence",
        type=float,
        default=2.4,
        help="Sherpa endpoint trailing silence for rule 1, in seconds.",
    )
    parser.add_argument(
        "--sherpa-endpoint-max-utterance",
        type=float,
        default=20.0,
        help="Sherpa endpoint maximum utterance length, in seconds.",
    )
    parser.add_argument(
        "--sherpa-hotwords-file",
        help="Optional Sherpa hotwords file for command/app biasing.",
    )
    parser.add_argument(
        "--sherpa-hotwords-score",
        type=float,
        default=1.5,
        help="Sherpa hotword score when --sherpa-hotwords-file is set.",
    )
    parser.add_argument(
        "--sherpa-blank-penalty",
        type=float,
        default=0.0,
        help="Sherpa blank symbol penalty.",
    )
    parser.add_argument(
        "--sherpa-vad-model",
        help="Optional path to Sherpa Silero VAD ONNX model for neural VAD gating.",
    )
    parser.add_argument(
        "--sherpa-vad-buffer-seconds",
        type=float,
        default=30.0,
        help="Sherpa VAD ring buffer size in seconds.",
    )
    return parser.parse_args(argv)


def _parse_device(device: str | None) -> int | str | None:
    if device is None:
        return None
    stripped = device.strip()
    if stripped.isdecimal():
        return int(stripped)
    return device


def _parse_capture_sample_rate(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip().casefold()
    if stripped in {"", "auto", "default", "native"}:
        return None
    return int(stripped)


if __name__ == "__main__":
    main()
