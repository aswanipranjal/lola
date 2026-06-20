import unittest

from lola.events import Intent
from lola.tools import DryRunToolExecutor


class DryRunToolExecutorTest(unittest.TestCase):
    def test_formats_tool_plan_steps(self):
        result = DryRunToolExecutor().execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_brave_browser", "args": {}},
                        {"tool": "open_tab", "args": {"url": "https://gmail.com"}},
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(
            result.message,
            "dry-run plan: open_brave_browser() -> open_tab(url='https://gmail.com')",
        )


if __name__ == "__main__":
    unittest.main()
