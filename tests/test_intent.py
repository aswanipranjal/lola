import json
import tempfile
import unittest
from pathlib import Path

from lola.events import SpeechSegment
from lola.intent import (
    IntentParser,
    OllamaIntentConfig,
    OllamaIntentError,
    OllamaIntentParser,
    OpenAIIntentConfig,
    OpenAIIntentError,
    OpenAIIntentParser,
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
        self.assertIn("task_frame", prompt)
        self.assertIn("task_frame.recipient", prompt)
        self.assertIn("task_frame.message", prompt)
        self.assertIn("Do not type the app name as part of the recipient", prompt)
        self.assertIn("app_affordances", prompt)
        self.assertIn("already selected task target", prompt)
        self.assertIn("press_hotkey(keys='enter')", prompt)


class OpenAIIntentParserTest(unittest.TestCase):
    def test_parses_valid_tool_plan(self):
        parser = FakeOpenAIIntentParser(
            {
                "should_act": True,
                "confidence": 0.94,
                "intent": "send_message",
                "task_frame": {
                    "type": "send_message",
                    "app": "Slack",
                    "recipient": "Pranjal",
                    "message": "Hi",
                },
                "steps": [{"tool": "type_text", "args": {"text": "Hi"}}],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )

        intent = parser.parse(SpeechSegment("send Hi"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["intent"], "send_message")
        self.assertEqual(intent.slots["task_frame"]["recipient"], "Pranjal")
        self.assertEqual(intent.slots["steps"], [{"tool": "type_text", "args": {"text": "Hi"}}])

    def test_normalizes_tool_call_shaped_response(self):
        parser = FakeOpenAIIntentParser(
            {
                "name": "open_app",
                "parameters": {"app": "Slack"},
            }
        )

        intent = parser.parse(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["intent"], "open_app")
        self.assertEqual(intent.slots["steps"], [{"tool": "open_app", "args": {"app": "Slack"}}])

    def test_normalizes_steps_response_without_should_act(self):
        parser = FakeOpenAIIntentParser(
            {
                "intent": "tool_plan",
                "steps": [{"tool": "open_gmail", "args": {}}],
            }
        )

        intent = parser.parse(SpeechSegment("open brave and open my gmail"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["intent"], "tool_plan")
        self.assertEqual(intent.slots["steps"], [{"tool": "open_gmail", "args": {}}])

    def test_normalizes_step_parameters_response(self):
        parser = FakeOpenAIIntentParser(
            {
                "intent": "tool_plan",
                "steps": [{"tool": "open_app", "parameters": {"app": "Slack"}}],
            }
        )

        intent = parser.parse(SpeechSegment("open slack"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertEqual(intent.slots["steps"], [{"tool": "open_app", "args": {"app": "Slack"}}])

    def test_normalizes_should_act_response_missing_optional_fields(self):
        parser = FakeOpenAIIntentParser(
            {
                "should_act": True,
                "confidence": 0.9,
                "intent": "search_email",
                "task_frame": {"type": "type_text", "text": "Rahul"},
                "steps": [
                    {
                        "tool": "click_ui",
                        "args": {
                            "target": "group",
                            "element_id": "elem_15",
                            "app": "Brave Browser",
                            "snapshot": "snap-1",
                        },
                    },
                    {"tool": "type_text", "args": {"text": "Rahul"}},
                ],
            }
        )

        intent = parser.parse(SpeechSegment("open gmail in brave search for Rahul"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "tool_plan")
        self.assertFalse(intent.slots["needs_confirmation"])
        self.assertIsNone(intent.slots["clarifying_question"])
        self.assertEqual(intent.slots["task_frame"]["text"], "Rahul")
        self.assertEqual(intent.slots["steps"][1], {"tool": "type_text", "args": {"text": "Rahul"}})

    def test_invalid_openai_plan_returns_unknown(self):
        parser = FakeOpenAIIntentParser({"unexpected": True})

        intent = parser.parse(SpeechSegment("open slack"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")
        self.assertEqual(intent.slots["reason"], "openai_intent_unavailable")
        self.assertIn("plan.should_act", intent.slots["error"])

    def test_can_require_wake_word(self):
        parser = FakeOpenAIIntentParser(
            {
                "should_act": True,
                "confidence": 0.9,
                "intent": "open_app",
                "steps": [{"tool": "open_app", "args": {"app": "Slack"}}],
                "needs_confirmation": False,
                "clarifying_question": None,
            },
            config=OpenAIIntentConfig(require_wake_word=True),
        )

        self.assertIsNone(parser.parse(SpeechSegment("open slack")))

    def test_openai_failure_returns_unknown(self):
        parser = FakeOpenAIIntentParser(OpenAIIntentError("OPENAI_API_KEY is not set"))

        intent = parser.parse(SpeechSegment("open slack"))

        self.assertIsNotNone(intent)
        assert intent is not None
        self.assertEqual(intent.name, "unknown")
        self.assertEqual(intent.slots["reason"], "openai_intent_unavailable")
        self.assertEqual(intent.slots["error"], "OPENAI_API_KEY is not set")

    def test_user_prompt_includes_context_snapshot(self):
        parser = FakeOpenAIIntentParser(
            {
                "should_act": False,
                "confidence": 0.2,
                "intent": "unknown",
                "steps": [],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )
        parser.set_context({"recent_transcripts": ["open slack"]})

        payload = json.loads(parser._build_user_prompt("send Hi"))

        self.assertEqual(payload["user_transcript"], "send Hi")
        self.assertEqual(payload["current_context"]["recent_transcripts"], ["open slack"])

    def test_user_content_includes_latest_observation_screenshot(self):
        parser = FakeOpenAIIntentParser(
            {
                "should_act": False,
                "confidence": 0.2,
                "intent": "unknown",
                "steps": [],
                "needs_confirmation": False,
                "clarifying_question": None,
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            screenshot = Path(temp_dir) / "screen.png"
            screenshot.write_bytes(b"fake-png")
            parser.set_context(
                {
                    "recent_tool_results": [
                        {
                            "message": json.dumps(
                                {
                                    "type": "peekaboo_observation",
                                    "screenshot_path": str(screenshot),
                                    "screenshot_mime_type": "image/png",
                                }
                            )
                        }
                    ]
                }
            )

            content = parser._build_user_content("click search")

        self.assertIsInstance(content, list)
        assert isinstance(content, list)
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))


class FakeOllamaIntentParser(OllamaIntentParser):
    def __init__(self, response, config=None):
        super().__init__(config=config)
        self._response = response

    def _request_plan(self, command: str):
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class FakeOpenAIIntentParser(OpenAIIntentParser):
    def __init__(self, response, config=None):
        super().__init__(config=config)
        self._response = response

    def _request_plan(self, command: str):
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


if __name__ == "__main__":
    unittest.main()
