import unittest

from lola.agent_runtime import AgentRuntime
from lola.events import Intent, SpeechSegment, ToolResult


class FakePlanner:
    def __init__(self, intents):
        self._intents = list(intents)
        self.contexts = []

    def set_context(self, context):
        self.contexts.append(context)

    def parse(self, segment):
        if not self._intents:
            return None
        return self._intents.pop(0)


class FakeExecutor:
    def __init__(self, messages=None):
        self.intents = []
        self._messages = list(messages or [])

    def execute(self, intent):
        self.intents.append(intent)
        message = self._messages.pop(0) if self._messages else "executed"
        return ToolResult(ok=True, message=message, intent=intent)


class AgentRuntimeTest(unittest.TestCase):
    def test_passes_context_to_planner_and_records_tool_result(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "open_brave_browser", "args": {}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open brave",
                )
            ]
        )
        executor = FakeExecutor()
        runtime = AgentRuntime(planner=planner, tools=executor, log=lambda _: None)

        result = runtime.handle_segment(SpeechSegment("open brave"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(len(executor.intents), 1)
        self.assertEqual(planner.contexts[0]["recent_transcripts"], ["open brave"])
        self.assertEqual(runtime.context.results[0].message, "executed")
        self.assertEqual(runtime.context.results[0].steps[0]["tool"], "open_brave_browser")

    def test_unknown_command_does_not_execute_tools(self):
        planner = FakePlanner([Intent(name="unknown", raw_text="do something vague")])
        executor = FakeExecutor()
        runtime = AgentRuntime(planner=planner, tools=executor, log=lambda _: None)

        result = runtime.handle_segment(SpeechSegment("do something vague"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertFalse(result.ok)
        self.assertEqual(result.message, "unknown command")
        self.assertEqual(executor.intents, [])
        self.assertEqual(runtime.context.results[0].message, "unknown command")

    def test_prior_result_is_available_on_next_turn(self):
        planner = FakePlanner(
            [
                Intent(name="noop", raw_text="first"),
                Intent(name="noop", raw_text="second"),
            ]
        )
        executor = FakeExecutor()
        runtime = AgentRuntime(planner=planner, tools=executor, log=lambda _: None)

        runtime.handle_segment(SpeechSegment("first"))
        runtime.handle_segment(SpeechSegment("second"))

        second_context = planner.contexts[1]
        self.assertEqual(second_context["recent_transcripts"], ["first", "second"])
        self.assertEqual(second_context["recent_tool_results"][0]["message"], "executed")

    def test_multi_step_loop_replans_with_prior_tool_result(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "open_app", "args": {"app": "Spotify"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="play a song on spotify",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "observe_screen", "args": {"app": "Spotify"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="play a song on spotify",
                ),
            ]
        )
        executor = FakeExecutor(messages=["opened Spotify", '{"type":"peekaboo_observation"}'])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("play a song on spotify"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["open_app", "observe_screen"],
        )
        self.assertIn("agent ran: open_app -> observe_screen", result.message)
        self.assertEqual(planner.contexts[1]["recent_tool_results"][0]["message"], "opened Spotify")
        self.assertEqual(
            planner.contexts[1]["agent_loop"]["remaining_goal"],
            "play a song on spotify",
        )
        self.assertIn(
            "should_act=false is valid only when the entire active_request is done",
            planner.contexts[1]["agent_loop"]["instruction"],
        )
        self.assertIn(
            "open Spotify and play In The End",
            planner.contexts[1]["agent_loop"]["completion_rule"],
        )

    def test_multi_step_loop_executes_only_first_planned_step_each_iteration(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [
                            {"tool": "open_app", "args": {"app": "Spotify"}},
                            {"tool": "click_ui", "args": {"target": "Search"}},
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="play a song on spotify",
                ),
                Intent(name="unknown", raw_text="play a song on spotify"),
            ]
        )
        executor = FakeExecutor(messages=["opened Spotify"])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("play a song on spotify"))

        self.assertIsNotNone(result)
        self.assertEqual(len(executor.intents), 1)
        self.assertEqual(executor.intents[0].slots["steps"], [{"tool": "open_app", "args": {"app": "Spotify"}}])

    def test_multi_step_loop_forces_observe_after_click_before_replan(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [
                            {"tool": "click_ui", "args": {"element_id": "elem_24", "app": "WhatsApp"}},
                            {"tool": "type_text", "args": {"text": "Hi"}},
                            {"tool": "press_hotkey", "args": {"keys": "enter"}},
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
                Intent(name="unknown", raw_text="open whatsapp and send Hi to Pallavi"),
                Intent(name="unknown", raw_text="open whatsapp and send Hi to Pallavi"),
            ]
        )
        executor = FakeExecutor(messages=["clicked Pallavi", '{"type":"peekaboo_observation"}'])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=4,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open whatsapp and send Hi to Pallavi"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["click_ui", "observe_screen"],
        )
        self.assertEqual(
            executor.intents[1].slots["steps"],
            [{"tool": "observe_screen", "args": {"app": "WhatsApp"}}],
        )
        self.assertIn("agent ran: click_ui -> observe_screen", result.message)

    def test_multi_step_loop_acts_after_forced_observation(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [
                            {"tool": "click_ui", "args": {"element_id": "elem_24"}},
                            {"tool": "type_text", "args": {"text": "Hi"}},
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "type_text", "args": {"text": "Hi"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
            ]
        )
        executor = FakeExecutor(messages=["clicked Pallavi", '{"type":"peekaboo_observation"}', "typed text"])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=4,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open whatsapp and send Hi to Pallavi"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["click_ui", "observe_screen", "type_text", "press_hotkey"],
        )
        self.assertIn("agent ran: click_ui -> observe_screen -> type_text -> press_hotkey", result.message)

    def test_multi_step_loop_forces_enter_after_typing_send_message(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(messages=["typed text", "pressed enter"])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["type_text", "press_hotkey"],
        )
        self.assertEqual(
            executor.intents[1].slots["steps"],
            [{"tool": "press_hotkey", "args": {"keys": "enter", "app": "Slack"}}],
        )
        self.assertIn("agent ran: type_text -> press_hotkey", result.message)

    def test_multi_step_loop_finishes_send_after_verified_active_context_at_budget(self):
        active_chat_observation = (
            '{"type":"peekaboo_observation","app":"Slack","task_hints":'
            '{"intent_family":"send_message","message_text":"HI","recipient":"Pranjal",'
            '"active_context":{"label":"Pranjal (DM) - Proximity - Slack",'
            '"reason":"screen title or main container matches requested recipient"}}}'
        )
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "open_app", "args": {"app": "Slack"}}]},
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}]},
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Slack"}}]},
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "type_text", "args": {"text": "Pranjal", "app": "Slack"}}]},
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}]},
                    raw_text="open slack send HI to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                "opened Slack",
                '{"type":"peekaboo_observation","app":"Slack"}',
                "opened switcher",
                "typed recipient",
                "selected recipient",
                active_chat_observation,
                "typed message",
                "sent message",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=6,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack send HI to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            [
                "open_app",
                "observe_screen",
                "press_hotkey",
                "type_text",
                "press_hotkey",
                "observe_screen",
                "type_text",
                "press_hotkey",
            ],
        )
        self.assertEqual(
            executor.intents[-2].slots["steps"],
            [{"tool": "type_text", "args": {"text": "HI", "app": "Slack"}}],
        )
        self.assertEqual(
            executor.intents[-1].slots["steps"],
            [{"tool": "press_hotkey", "args": {"keys": "enter", "app": "Slack"}}],
        )
        self.assertIn("agent ran: open_app -> observe_screen", result.message)

    def test_multi_step_loop_does_not_continue_pending_clicks(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [
                            {"tool": "click_ui", "args": {"element_id": "elem_1"}},
                            {"tool": "click_ui", "args": {"element_id": "elem_2"}},
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="click through a UI",
                ),
                Intent(name="unknown", raw_text="click through a UI"),
            ]
        )
        executor = FakeExecutor(messages=["clicked first"])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("click through a UI"))

        self.assertIsNotNone(result)
        self.assertEqual(len(executor.intents), 2)
        self.assertEqual(executor.intents[0].slots["steps"], [{"tool": "click_ui", "args": {"element_id": "elem_1"}}])
        self.assertEqual(executor.intents[1].slots["steps"], [{"tool": "observe_screen", "args": {}}])


if __name__ == "__main__":
    unittest.main()
