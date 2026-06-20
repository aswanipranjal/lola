import unittest

from lola.agent_runtime import AgentRuntime, ExecutionRecord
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
        self.assertEqual(
            planner.contexts[0]["app_affordances"]["Spotify"]["capabilities"]["search_shortcut"],
            "cmd+k",
        )

    def test_planner_context_includes_finder_search_affordance(self):
        planner = FakePlanner([Intent(name="unknown", raw_text="search for passport in finder")])
        executor = FakeExecutor()
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=1,
            log=lambda _: None,
        )

        runtime.handle_segment(SpeechSegment("search for passport in finder"))

        self.assertEqual(
            planner.contexts[0]["app_affordances"]["Finder"]["capabilities"]["search_shortcut"],
            "cmd+f",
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
            confirm_send=lambda _: True,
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
                        "task_frame": {
                            "type": "send_message",
                            "app": "WhatsApp",
                            "recipient": "Pallavi",
                            "message": "Hi",
                        },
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
                        "task_frame": {
                            "type": "send_message",
                            "app": "WhatsApp",
                            "recipient": "Pallavi",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                "clicked Pallavi",
                (
                    '{"type":"peekaboo_observation","app":"WhatsApp",'
                    '"input_candidates":[{"label":"Message Pallavi","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
                "sent message",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=4,
            log=lambda _: None,
            confirm_send=lambda _: True,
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
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"input_candidates":[{"label":"Message Pranjal","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
                "pressed enter",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text", "press_hotkey"],
        )
        self.assertEqual(
            executor.intents[2].slots["steps"],
            [{"tool": "press_hotkey", "args": {"keys": "enter", "app": "Slack"}}],
        )
        self.assertIn("agent ran: observe_screen -> type_text -> press_hotkey", result.message)

    def test_multi_step_loop_observes_before_type_text_without_readiness_context(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "type_text", "args": {"text": "Pranjal", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and search Pranjal",
                ),
                Intent(name="unknown", raw_text="open slack and search Pranjal"),
            ]
        )
        executor = FakeExecutor(messages=['{"type":"peekaboo_observation","app":"Slack"}'])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and search Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen"],
        )
        self.assertEqual(
            executor.intents[0].slots["steps"],
            [{"tool": "observe_screen", "args": {"app": "Slack"}}],
        )

    def test_multi_step_loop_allows_type_text_after_text_entry_hotkey(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and search Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "steps": [{"tool": "type_text", "args": {"text": "Pranjal", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and search Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(messages=["opened switcher", "typed recipient"])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and search Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["press_hotkey", "type_text"],
        )

    def test_multi_step_loop_allows_type_text_after_text_entry_hotkey_and_observe(self):
        task_frame = {
            "type": "search_and_play",
            "app": "Spotify",
            "query": "In the end",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Spotify"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open spotify and search for In the end",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Spotify"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open spotify and search for In the end",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "In the end", "app": "Spotify"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open spotify and search for In the end",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                "opened search",
                (
                    '{"type":"peekaboo_observation","app":"Spotify",'
                    '"input_candidates":[],"elements":[{"label":"Spotify","role":"menu","id":"menu_1"}]}'
                ),
                "typed query",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open spotify and search for In the end"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["press_hotkey", "observe_screen", "type_text", "press_hotkey"],
        )

    def test_multi_step_loop_forces_enter_after_search_text(self):
        task_frame = {
            "type": "search_emails",
            "app": "Gmail",
            "recipient": "Rahul",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Brave Browser"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Hey Lola can you search for emails from Rahul?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "from:Rahul", "app": "Gmail"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Hey Lola can you search for emails from Rahul?",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Brave Browser",'
                    '"input_candidates":[{"label":"Search mail","role":"search field","id":"elem_2"}]}'
                ),
                "typed query",
                "submitted search",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("Hey Lola can you search for emails from Rahul?"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text", "press_hotkey"],
        )
        self.assertEqual(
            executor.intents[-1].slots["steps"],
            [{"tool": "press_hotkey", "args": {"keys": "enter", "app": "Gmail"}}],
        )

    def test_multi_step_loop_replans_search_text_when_only_address_field_is_visible(self):
        task_frame = {
            "type": "search_emails",
            "app": "Gmail",
            "recipient": "Rahul",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Brave Browser"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Hey Lola can you search for emails from Rahul?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "from:Rahul", "app": "Gmail"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Hey Lola can you search for emails from Rahul?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [
                            {
                                "tool": "open_tab",
                                "args": {
                                    "url": "https://mail.google.com/mail/u/0/#search/from%3ARahul",
                                    "browser": "brave",
                                },
                            }
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="Hey Lola can you search for emails from Rahul?",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Brave Browser",'
                    '"input_candidates":[{"label":"mail.google.com/mail/u/0/#inbox",'
                    '"role":"textField","id":"elem_2"}]}'
                ),
                "opened search url",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("Hey Lola can you search for emails from Rahul?"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "open_tab"],
        )
        self.assertIn("type_text blocked", runtime.context.results[1].message)

    def test_multi_step_loop_observes_task_app_when_search_text_starts_from_stale_observation(self):
        task_frame = {
            "type": "search_files",
            "app": "Finder",
            "query": "passport",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "passport"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Can you search for my passport in Finder?",
                )
            ]
        )
        executor = FakeExecutor(messages=['{"type":"peekaboo_observation","app":"Finder"}'])
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=1,
            log=lambda _: None,
        )
        runtime.context.add_result(
            ExecutionRecord(
                transcript="previous",
                intent="tool_plan",
                steps=({"tool": "observe_screen", "args": {"app": "Brave Browser"}},),
                ok=True,
                message='{"type":"peekaboo_observation","app":"Brave Browser"}',
                task_frame={"type": "search_emails", "app": "Gmail", "query": "Rahul"},
            )
        )

        result = runtime.handle_segment(SpeechSegment("Can you search for my passport in Finder?"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            executor.intents[0].slots["steps"],
            [{"tool": "observe_screen", "args": {"app": "Finder"}}],
        )

    def test_multi_step_loop_blocks_type_text_when_latest_observation_has_no_input(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"elements":[{"label":"Pranjal profile","role":"group","id":"elem_1"}]}'
                )
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertFalse(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen"],
        )
        self.assertIn("type_text blocked", result.message)

    def test_multi_step_loop_allows_type_text_when_active_conversation_matches_task_frame(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"elements":[{"label":"Pranjal (DM) - Proximity - Slack",'
                    '"role":"group","id":"elem_1","clickable":false,'
                    '"ui_kind":"root_container"}]}'
                ),
                "typed text",
                "sent message",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text", "press_hotkey"],
        )

    def test_multi_step_loop_allows_type_text_when_latest_observation_has_input_candidate(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"input_candidates":[{"label":"Message Pranjal","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
                "sent message",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text", "press_hotkey"],
        )

    def test_multi_step_loop_blocks_send_text_on_profile_or_search_input(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "WhatsApp",
                            "recipient": "Pallavi",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "WhatsApp"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": {
                            "type": "send_message",
                            "app": "WhatsApp",
                            "recipient": "Pallavi",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open whatsapp and send Hi to Pallavi",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"WhatsApp",'
                    '"input_candidates":[{"label":"Search in profile","role":"text field","id":"elem_2"}],'
                    '"elements":[{"label":"Pallavi","role":"button","id":"elem_40"},'
                    '{"label":"Contact info","role":"group","id":"elem_41"}]}'
                )
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=2,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("open whatsapp and send Hi to Pallavi"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertFalse(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen"],
        )
        self.assertIn("type_text blocked", result.message)

    def test_multi_step_loop_does_not_send_without_confirmation(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"input_candidates":[{"label":"Message Pranjal","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text"],
        )
        self.assertIn("send cancelled; draft left typed", result.message)

    def test_multi_step_loop_does_not_send_when_confirmation_is_denied(self):
        prompts = []
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Pranjal",
                            "message": "Hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"input_candidates":[{"label":"Message Pranjal","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
            confirm_send=lambda prompt: prompts.append(prompt) or False,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(prompts, ["Send the drafted message?"])
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text"],
        )

    def test_multi_step_loop_forces_enter_after_planner_send_message_intent(self):
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Tanjol",
                            "message": "hi",
                        },
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Taylor open slack and chain hi to Tanjol",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "intent": "send_message",
                        "task_frame": {
                            "type": "send_message",
                            "app": "Slack",
                            "recipient": "Tanjol",
                            "message": "hi",
                        },
                        "steps": [{"tool": "type_text", "args": {"text": "hi"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="Taylor open slack and chain hi to Tanjol",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"input_candidates":[{"label":"Message Tanjol","role":"text field","id":"elem_2"}]}'
                ),
                "typed text",
                "pressed enter",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("Taylor open slack and chain hi to Tanjol"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "type_text", "press_hotkey"],
        )
        self.assertIn("agent ran: observe_screen -> type_text -> press_hotkey", result.message)

    def test_multi_step_loop_finishes_send_from_llm_task_frame(self):
        active_chat_observation = (
            '{"type":"peekaboo_observation","app":"Slack",'
            '"input_candidates":[{"label":"Message Pranjal","role":"text field","id":"elem_2"}]}'
        )
        task_frame = {
            "type": "send_message",
            "app": "Slack",
            "recipient": "Pranjal",
            "message": "HI",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "open_app", "args": {"app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "Pranjal", "app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "press_hotkey", "args": {"keys": "enter", "app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                    },
                    raw_text="open slack send HI to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "HI", "app": "Slack"}}],
                    },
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
            max_steps=8,
            log=lambda _: None,
            confirm_send=lambda _: True,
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

    def test_multi_step_loop_rejects_non_actionable_root_container_click_and_replans(self):
        task_frame = {
            "type": "send_message",
            "app": "Slack",
            "recipient": "Pranjal",
            "message": "Hi",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [
                            {
                                "tool": "click_ui",
                                "args": {"element_id": "elem_1", "app": "Slack"},
                            }
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Slack"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="open slack and send Hi to Pranjal",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Slack",'
                    '"elements":[{"label":"Pranjal (DM) - Proximity - Slack",'
                    '"role":"group","id":"elem_1","clickable":false,'
                    '"ui_kind":"root_container"}]}'
                ),
                "opened switcher",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=3,
            log=lambda _: None,
        )

        result = runtime.handle_segment(SpeechSegment("open slack and send Hi to Pranjal"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "press_hotkey"],
        )
        self.assertIn("click_ui blocked", runtime.context.results[1].message)
        self.assertIn("click_ui blocked", planner.contexts[2]["recent_tool_results"][1]["message"])

    def test_multi_step_loop_rejects_clicking_selected_target_header_and_replans(self):
        task_frame = {
            "type": "send_message",
            "app": "Whatsapp",
            "recipient": "Pallavi",
            "message": "Hi",
        }
        planner = FakePlanner(
            [
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "observe_screen", "args": {"app": "Whatsapp"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="can you send Hi to Pallavi on Whatsapp?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [
                            {
                                "tool": "click_ui",
                                "args": {
                                    "element_id": "elem_24",
                                    "target": "Received from Pallavi",
                                    "app": "Whatsapp",
                                },
                            }
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="can you send Hi to Pallavi on Whatsapp?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [
                            {
                                "tool": "click_ui",
                                "args": {
                                    "element_id": "elem_40",
                                    "target": "Pallavi",
                                    "app": "Whatsapp",
                                },
                            }
                        ],
                        "needs_confirmation": False,
                    },
                    raw_text="can you send Hi to Pallavi on Whatsapp?",
                ),
                Intent(
                    name="tool_plan",
                    slots={
                        "task_frame": task_frame,
                        "steps": [{"tool": "type_text", "args": {"text": "Hi", "app": "Whatsapp"}}],
                        "needs_confirmation": False,
                    },
                    raw_text="can you send Hi to Pallavi on Whatsapp?",
                ),
            ]
        )
        executor = FakeExecutor(
            messages=[
                (
                    '{"type":"peekaboo_observation","app":"Whatsapp",'
                    '"elements":[{"label":"Received from Pallavi","role":"button","id":"elem_24"}]}'
                ),
                '{"type":"peekaboo_action","action":"click_ui","clicked_element":"Received from Pallavi"}',
                (
                    '{"type":"peekaboo_observation","app":"Whatsapp",'
                    '"input_candidates":[{"label":"Message","role":"text field","id":"elem_99"}],'
                    '"elements":[{"label":"Pallavi","role":"button","id":"elem_40"}]}'
                ),
                "typed text",
                "sent message",
            ]
        )
        runtime = AgentRuntime(
            planner=planner,
            tools=executor,
            max_steps=5,
            log=lambda _: None,
            confirm_send=lambda _: True,
        )

        result = runtime.handle_segment(SpeechSegment("can you send Hi to Pallavi on Whatsapp?"))

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result.ok)
        self.assertEqual(
            [intent.slots["steps"][0]["tool"] for intent in executor.intents],
            ["observe_screen", "click_ui", "observe_screen", "type_text", "press_hotkey"],
        )
        self.assertIn("state evidence", runtime.context.results[3].message)
        self.assertIn("state evidence", planner.contexts[3]["recent_tool_results"][3]["message"])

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
