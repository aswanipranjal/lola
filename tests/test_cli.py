import unittest

from lola.cli import _parse_device, parse_args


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


if __name__ == "__main__":
    unittest.main()
