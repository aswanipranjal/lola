import unittest

from lola.tool_registry import DEFAULT_TOOL_REGISTRY


class ToolRegistryTest(unittest.TestCase):
    def test_default_registry_exposes_safe_planner_tools(self):
        names = DEFAULT_TOOL_REGISTRY.names

        self.assertIn("open_brave_browser", names)
        self.assertIn("open_gmail", names)
        self.assertIn("open_tab", names)
        self.assertNotIn("run_shell", names)

    def test_prompt_block_contains_tool_descriptions(self):
        prompt = DEFAULT_TOOL_REGISTRY.prompt_block(("open_brave_browser", "open_gmail"))

        self.assertIn("open_brave_browser", prompt)
        self.assertIn("Open or focus Brave Browser only", prompt)
        self.assertIn("open_gmail", prompt)
        self.assertIn("Use only when the user explicitly asks", prompt)
        self.assertNotIn("open_tab", prompt)


if __name__ == "__main__":
    unittest.main()
