import unittest

from lola.asr import StaticASR
from lola.events import Intent, SpeechSegment
from lola.intent import IntentParser
from lola.pipeline import IntentToolOrchestrator, VoiceAgent
from lola.tools import DryRunToolExecutor


class VoiceAgentTest(unittest.TestCase):
    def test_pipeline_executes_woken_command(self):
        logs: list[str] = []
        agent = VoiceAgent(
            asr=StaticASR(["background words", "lola open safari"]),
            parser=IntentParser(),
            tools=DryRunToolExecutor(),
            log=logs.append,
        )

        agent.run()

        self.assertEqual(
            logs,
            [
                "listening....",
                "heard: background words",
                "ignored: background words",
                "listening....",
                "heard: lola open safari",
                "ok: dry-run: open_app {'app': 'Safari'}",
                "listening....",
            ],
        )

    def test_reports_ollama_intent_unavailable(self):
        agent = VoiceAgent(
            asr=StaticASR([]),
            parser=IntentParser(),
            tools=DryRunToolExecutor(),
        )

        result = agent.handle_intent(
            Intent(
                name="unknown",
                slots={
                    "reason": "ollama_intent_unavailable",
                    "error": "connection refused",
                    "text": "Can you open brave browser?",
                },
            )
        )

        self.assertFalse(result.ok)
        self.assertEqual(result.message, "unknown command")


class IntentToolOrchestratorTest(unittest.TestCase):
    def test_handles_final_text(self):
        logs: list[str] = []
        orchestrator = IntentToolOrchestrator(
            parser=IntentParser(),
            tools=DryRunToolExecutor(),
            log=logs.append,
        )

        result = orchestrator.handle_text("lola open safari", language="en")

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(result.message, "dry-run: open_app {'app': 'Safari'}")

    def test_ignores_non_final_segments(self):
        logs: list[str] = []
        orchestrator = IntentToolOrchestrator(
            parser=IntentParser(),
            tools=DryRunToolExecutor(),
            log=logs.append,
        )

        result = orchestrator.handle_segment(SpeechSegment("lola open safari", final=False))

        self.assertIsNone(result)
        self.assertEqual(logs, ["ignored: lola open safari"])


if __name__ == "__main__":
    unittest.main()
