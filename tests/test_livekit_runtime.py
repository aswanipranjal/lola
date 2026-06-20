import unittest
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from lola.livekit_runtime import (
    LiveKitRuntimeConfig,
    _frame_to_mono_samples,
    _observed_sounddevice_blocks,
    parse_args,
)


class LiveKitRuntimeConfigTest(unittest.TestCase):
    def test_parse_args_separates_livekit_subcommand(self):
        config, livekit_args = parse_args(
            [
                "--agent-name",
                "lola-local",
                "--language",
                "en",
                "--ollama-model",
                "qwen2.5:14b",
                "dev",
            ]
        )

        self.assertEqual(
            config,
            LiveKitRuntimeConfig(
                agent_name="lola-local",
                language="en",
                audio_source="local-mic",
                stt_provider="local-faster-whisper",
                livekit_stt_model="deepgram/nova-3",
                model="base",
                model_device="cpu",
                compute_type="int8",
                beam_size=1,
                sample_rate=16_000,
                debug_audio=False,
                device=None,
                vad_mode="adaptive",
                start_threshold=0.015,
                stop_threshold=0.010,
                silence_ms=700,
                min_speech_ms=250,
                max_utterance_ms=12_000,
                noise_multiplier=5.0,
                noise_update_alpha=0.05,
                denoise_mode="off",
                denoise_strength=1.0,
                denoise_min_gain=0.15,
                noise_profile_ms=1_000,
                ollama_model="qwen2.5:14b",
                ollama_host="http://localhost:11434",
                ollama_timeout=8.0,
                require_wake_word=False,
                debug_intent=False,
            ),
        )
        self.assertEqual(livekit_args, ["dev"])

    def test_converts_stereo_int16_frame_to_resampled_mono(self):
        frame = FakeAudioFrame(
            data=np.array([16384, 0, 0, 16384], dtype=np.int16).tobytes(),
            sample_rate=32_000,
            num_channels=2,
        )

        samples = _frame_to_mono_samples(frame, target_sample_rate=16_000)

        self.assertEqual(len(samples), 1)
        self.assertAlmostEqual(samples[0], 0.25, places=5)

    def test_observed_sounddevice_blocks_prints_audio_detection(self):
        config = LiveKitRuntimeConfig()
        with (
            patch("lola.livekit_runtime._sounddevice_blocks", return_value=iter([[0.0], [0.02]])),
            patch("lola.livekit_runtime.time.monotonic", side_effect=[0.0, 0.1]),
            patch("builtins.print") as mock_print,
        ):
            blocks = list(_observed_sounddevice_blocks(_config_to_mic(config), debug_audio=False))

        self.assertEqual(blocks, [[0.0], [0.02]])
        self.assertEqual(
            [call.args[0] for call in mock_print.call_args_list],
            [
                "livekit: mic stream active rms=0.00000",
                "livekit: audio detected rms=0.02000",
            ],
        )


@dataclass(frozen=True)
class FakeAudioFrame:
    data: bytes
    sample_rate: int
    num_channels: int


def _config_to_mic(config: LiveKitRuntimeConfig):
    from lola.asr import MicrophoneConfig

    return MicrophoneConfig(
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


if __name__ == "__main__":
    unittest.main()
