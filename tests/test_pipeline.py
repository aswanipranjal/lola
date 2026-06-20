import unittest

from lola.asr import StaticASR
from lola.intent import IntentParser
from lola.pipeline import VoiceAgent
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
                "listening; prefix commands with 'lola'. type 'quit' to stop.",
                "ignored: background words",
                "ok: dry-run: open_app {'app': 'Safari'}",
            ],
        )


if __name__ == "__main__":
    unittest.main()
