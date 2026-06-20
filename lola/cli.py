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
    print_input_devices,
    probe_microphone,
)
from .intent import IntentParser
from .pipeline import VoiceAgent
from .tools import AppleScriptToolExecutor, DryRunToolExecutor


def main() -> None:
    args = parse_args()
    if args.list_devices:
        print_input_devices()
        return
    if args.mic_probe is not None:
        probe_microphone(build_microphone_config(args), seconds=args.mic_probe)
        return

    tools = AppleScriptToolExecutor() if args.tools == "applescript" else DryRunToolExecutor()
    agent = VoiceAgent(
        asr=build_asr(args),
        parser=IntentParser(),
        tools=tools,
    )
    agent.run()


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
        choices=("dry-run", "applescript"),
        default="dry-run",
        help="Tool execution backend.",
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
        "--asr-provider",
        choices=("faster-whisper", "moonshine"),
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
        help="Print Moonshine partial/final streamed transcript segments.",
    )
    return parser.parse_args(argv)


def _parse_device(device: str | None) -> int | str | None:
    if device is None:
        return None
    stripped = device.strip()
    if stripped.isdecimal():
        return int(stripped)
    return device


if __name__ == "__main__":
    main()
