import unittest

from lola.events import SpeechSegment
from lola.intent import IntentParser, OllamaIntentConfig, OllamaIntentError, OllamaIntentParser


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


class OllamaIntentParserTest(unittest.TestCase):
    def test_parses_unprefixed_command_by_default(self):
        parser = FakeOllamaIntentParser(
            {
                "should_act": True,
                "confidence": 0.89,
                "intent": "open_brave_browser",
                "steps": [{"tool": "open_brave_browser", "args": {}}],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )

        intent = parser.parse(SpeechSegment("Can you open brave browser?"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["intent"], "open_brave_browser")

    def test_can_require_wake_word(self):
        parser = FakeOllamaIntentParser(
            {
                "should_act": True,
                "confidence": 0.89,
                "intent": "open_brave_browser",
                "steps": [{"tool": "open_brave_browser", "args": {}}],
                "needs_confirmation": False,
                "clarifying_question": None,
            },
            config=OllamaIntentConfig(require_wake_word=True),
        )

        self.assertIsNone(parser.parse(SpeechSegment("Can you open brave browser?")))

    def test_parses_valid_tool_plan(self):
        parser = FakeOllamaIntentParser(
            {
                "should_act": True,
                "confidence": 0.91,
                "intent": "open_gmail",
                "steps": [
                    {"tool": "open_brave_browser", "args": {}},
                    {"tool": "open_gmail", "args": {}},
                ],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )

        intent = parser.parse(SpeechSegment("hey lola open my gmail in brave"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["intent"], "open_gmail")
        self.assertEqual(
            intent.slots["steps"],
            [
                {"tool": "open_brave_browser", "args": {}},
                {"tool": "open_gmail", "args": {}},
            ],
        )

    def test_falls_back_to_rule_parser_when_ollama_fails(self):
        parser = FakeOllamaIntentParser(OllamaIntentError("server unavailable"))

        intent = parser.parse(SpeechSegment("lola open safari"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "open_app")
        self.assertEqual(intent.slots["app"], "Safari")

    def test_unprefixed_ollama_failure_returns_unknown(self):
        parser = FakeOllamaIntentParser(OllamaIntentError("server unavailable"))

        intent = parser.parse(SpeechSegment("Can you open brave browser?"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")
        self.assertEqual(intent.slots["text"], "Can you open brave browser?")
        self.assertEqual(intent.slots["reason"], "ollama_intent_unavailable")
        self.assertEqual(intent.slots["error"], "server unavailable")

    def test_rejects_disallowed_tools_and_falls_back(self):
        parser = FakeOllamaIntentParser(
            {
                "should_act": True,
                "confidence": 0.8,
                "intent": "run_shell",
                "steps": [{"tool": "run_shell", "args": {"command": "rm -rf /"}}],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )

        intent = parser.parse(SpeechSegment("lola run a shell command"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")


class FakeOllamaIntentParser(OllamaIntentParser):
    def __init__(self, response, config=None):
        super().__init__(config=config)
        self._response = response

    def _request_plan(self, command: str):
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


if __name__ == "__main__":
    unittest.main()
