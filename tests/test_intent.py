import unittest

from lola.events import SpeechSegment
from lola.intent import IntentParser


class IntentParserTest(unittest.TestCase):
    def test_ignores_text_without_wake_word(self):
        parser = IntentParser()

        self.assertIsNone(parser.parse(SpeechSegment("open safari")))

    def test_parses_open_app_command(self):
        parser = IntentParser()

        intent = parser.parse(SpeechSegment("hey lola open chrome"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "open_app")
        self.assertEqual(intent.slots["app"], "Google Chrome")

    def test_parses_wake_word_with_punctuation(self):
        parser = IntentParser()

        intent = parser.parse(SpeechSegment("Hey, Lola, open Safari."))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "open_app")
        self.assertEqual(intent.slots["app"], "Safari")

    def test_parses_type_command(self):
        parser = IntentParser()

        intent = parser.parse(SpeechSegment("lola type hello world"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "type_text")
        self.assertEqual(intent.slots["text"], "hello world")


if __name__ == "__main__":
    unittest.main()
