import json
import unittest

from lola.events import SpeechSegment
from lola.intent import (
    IntentParser,
    OllamaIntentConfig,
    OllamaIntentError,
    OllamaIntentParser,
    _ollama_system_prompt,
)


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

    def test_ollama_failure_returns_unknown_even_with_wake_word(self):
        parser = FakeOllamaIntentParser(OllamaIntentError("server unavailable"))

        intent = parser.parse(SpeechSegment("lola open safari"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")
        self.assertEqual(intent.slots["text"], "open safari")
        self.assertEqual(intent.slots["reason"], "ollama_intent_unavailable")
        self.assertEqual(intent.slots["error"], "server unavailable")

    def test_unprefixed_ollama_failure_returns_unknown(self):
        parser = FakeOllamaIntentParser(OllamaIntentError("server unavailable"))

        intent = parser.parse(SpeechSegment("Can you open brave browser?"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")
        self.assertEqual(intent.slots["text"], "Can you open brave browser?")
        self.assertEqual(intent.slots["reason"], "ollama_intent_unavailable")
        self.assertEqual(intent.slots["error"], "server unavailable")

    def test_rejects_disallowed_tools_as_unknown(self):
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

    def test_user_prompt_includes_context_snapshot(self):
        parser = FakeOllamaIntentParser(
            {
                "should_act": False,
                "confidence": 0.2,
                "intent": "unknown",
                "steps": [],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )
        parser.set_context({"recent_transcripts": ["open brave"]})

        payload = json.loads(parser._build_user_prompt("now open gmail"))

        self.assertEqual(payload["user_transcript"], "now open gmail")
        self.assertEqual(payload["current_context"]["recent_transcripts"], ["open brave"])

    def test_system_prompt_tells_planner_to_continue_app_tasks(self):
        prompt = _ollama_system_prompt(("open_app", "observe_screen", "click_ui", "type_text", "press_hotkey"))

        self.assertIn("playing a song in Spotify", prompt)
        self.assertIn("Set should_act=false only after", prompt)
        self.assertIn("full active_request is complete", prompt)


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
