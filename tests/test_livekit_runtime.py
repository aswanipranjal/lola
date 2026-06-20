import unittest
from dataclasses import dataclass

import numpy as np

from lola.livekit_runtime import (
    LiveKitRuntimeConfig,
    _frame_to_mono_samples,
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


@dataclass(frozen=True)
class FakeAudioFrame:
    data: bytes
    sample_rate: int
    num_channels: int


if __name__ == "__main__":
    unittest.main()
