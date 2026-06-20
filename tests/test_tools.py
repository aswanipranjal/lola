import json
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path

from lola.events import Intent
from lola.tools import AppleScriptToolExecutor, DryRunToolExecutor, PeekabooToolExecutor


@dataclass
class FakeRunner:
    calls: list[tuple[list[str], bytes | None]] = field(default_factory=list)
    failures: dict[object, tuple[int, bytes]] = field(default_factory=dict)
    responses: dict[tuple[str, ...], bytes] = field(default_factory=dict)

    def __call__(self, argv, *, stdin=None):
        argv_list = list(argv)
        self.calls.append((argv_list, stdin))
        returncode, stderr = self.failures.get(
            tuple(argv_list),
            self.failures.get(argv_list[0], (0, b"")),
        )
        stdout = self.responses.get(tuple(argv_list), b"")
        return subprocess.CompletedProcess(
            args=argv_list,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
        )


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


class AppleScriptToolExecutorPlanTest(unittest.TestCase):
    def test_tool_plan_runs_each_step_in_order(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_app", "args": {"app": "Obsidian"}},
                        {"tool": "open_obsidian_note", "args": {}},
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.message, "ran: open_app -> open_obsidian_note")
        invoked = [argv[0] for argv, _ in runner.calls]
        self.assertEqual(invoked, ["/usr/bin/open", "osascript"])

    def test_tool_plan_aborts_on_step_failure(self):
        runner = FakeRunner(failures={"pbcopy": (1, b"pbcopy: no clipboard")})
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_app", "args": {"app": "Obsidian"}},
                        {"tool": "dictate_append", "args": {"text": "more"}},
                    ]
                },
            )
        )

        self.assertFalse(result.ok)
        self.assertIn("plan aborted at dictate_append", result.message)
        self.assertIn("ran: open_app", result.message)
        invoked = [argv[0] for argv, _ in runner.calls]
        self.assertEqual(invoked, ["/usr/bin/open", "pbcopy"])

    def test_tool_plan_rejects_unknown_tool(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={"steps": [{"tool": "rm_rf_root", "args": {}}]},
            )
        )

        self.assertFalse(result.ok)
        self.assertIn("unknown tool: rm_rf_root", result.message)
        self.assertEqual(runner.calls, [])


class OpenObsidianNoteTest(unittest.TestCase):
    def test_open_obsidian_note_without_text_runs_script_without_argv_text(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={"steps": [{"tool": "open_obsidian_note", "args": {}}]},
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(len(runner.calls), 1)
        argv, stdin = runner.calls[0]
        self.assertEqual(argv[0], "osascript")
        self.assertEqual(argv[1], "-e")
        self.assertEqual(len(argv), 3, msg=f"expected no trailing text argv, got {argv!r}")
        self.assertIsNone(stdin)
        self.assertIn('click menu item "New note"', argv[2])

    def test_open_obsidian_note_with_text_passes_text_as_argv(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_obsidian_note", "args": {"text": "hackathon notes"}}
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        argv, _ = runner.calls[0]
        self.assertEqual(argv[-1], "hackathon notes")


class DictateAppendTest(unittest.TestCase):
    def test_dictate_append_copies_text_then_pastes(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [{"tool": "dictate_append", "args": {"text": "second sentence."}}]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(len(runner.calls), 2)
        pbcopy_argv, pbcopy_stdin = runner.calls[0]
        osa_argv, osa_stdin = runner.calls[1]
        self.assertEqual(pbcopy_argv, ["pbcopy"])
        self.assertEqual(pbcopy_stdin, b"second sentence.")
        self.assertEqual(osa_argv[0], "osascript")
        self.assertIn('keystroke "v" using command down', osa_argv[2])
        self.assertIsNone(osa_stdin)


class BrowserToolExecutorTest(unittest.TestCase):
    def test_open_brave_and_gmail_plan_uses_macos_open(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_brave_browser", "args": {}},
                        {"tool": "open_gmail", "args": {}},
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.message, "ran: open_brave_browser -> open_gmail")
        self.assertEqual(
            [argv for argv, _ in runner.calls],
            [
                ["/usr/bin/open", "-a", "Brave Browser"],
                ["/usr/bin/open", "-a", "Brave Browser", "https://mail.google.com"],
            ],
        )

    def test_open_tab_rejects_non_http_urls(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_tab", "args": {"url": "file:///etc/passwd"}},
                    ]
                },
            )
        )

        self.assertFalse(result.ok)
        self.assertIn("invalid url for open_tab", result.message)
        self.assertEqual(runner.calls, [])

    def test_open_tab_supports_optional_browser_alias(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {
                            "tool": "open_tab",
                            "args": {"url": "https://example.com", "browser": "brave"},
                        },
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        argv, _ = runner.calls[0]
        self.assertEqual(argv, ["/usr/bin/open", "-a", "Brave Browser", "https://example.com"])

    def test_bad_required_args_return_clean_failure(self):
        runner = FakeRunner()
        executor = AppleScriptToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={"steps": [{"tool": "type_text", "args": {}}]},
            )
        )

        self.assertFalse(result.ok)
        self.assertIn("bad args for type_text", result.message)
        self.assertEqual(runner.calls, [])


class PeekabooToolExecutorTest(unittest.TestCase):
    def test_open_brave_and_gmail_plan_uses_peekaboo(self):
        runner = FakeRunner()
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_brave_browser", "args": {}},
                        {"tool": "open_gmail", "args": {}},
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(result.message, "ran: open_brave_browser -> open_gmail")
        self.assertEqual(
            [argv for argv, _ in runner.calls],
            [
                [
                    "peekaboo",
                    "app",
                    "launch",
                    "Brave Browser",
                    "--wait-until-ready",
                    "--json",
                ],
                [
                    "peekaboo",
                    "open",
                    "https://mail.google.com",
                    "--wait-until-ready",
                    "--json",
                    "--app",
                    "Brave Browser",
                ],
            ],
        )

    def test_open_tab_rejects_non_http_urls(self):
        runner = FakeRunner()
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={"steps": [{"tool": "open_tab", "args": {"url": "file:///tmp/a"}}]},
            )
        )

        self.assertFalse(result.ok)
        self.assertIn("invalid url for open_tab", result.message)
        self.assertEqual(runner.calls, [])

    def test_click_ui_supports_observed_element_id_and_snapshot(self):
        runner = FakeRunner()
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {
                            "tool": "click_ui",
                            "args": {
                                "element_id": "menuitem_106",
                                "snapshot": "snap-1",
                                "app": "brave",
                            },
                        }
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        argv, _ = runner.calls[0]
        self.assertEqual(
            argv,
            [
                "peekaboo",
                "click",
                "--on",
                "menuitem_106",
                "--app",
                "Brave Browser",
                "--snapshot",
                "snap-1",
                "--foreground",
                "--json",
            ],
        )

    def test_click_ui_compacts_peekaboo_json_result_for_context(self):
        click = (
            "peekaboo",
            "click",
            "--on",
            "elem_24",
            "--foreground",
            "--json",
        )
        runner = FakeRunner(
            responses={
                click: json.dumps(
                    {
                        "success": True,
                        "debug_logs": ["very noisy internal log"],
                        "data": {
                            "targetApp": "WhatsApp",
                            "clickedElement": (
                                "Button: Your message, whats happening, "
                                "20Juneat11:53 PM, Sent to Pallavi, Delivered, Pinned"
                            ),
                            "targetPoint": {
                                "elementId": "elem_24",
                                "snapshotId": "snap-1",
                            },
                        },
                    }
                ).encode("utf-8")
            }
        )
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="click_ui",
                raw_text="open whatsapp and send Hi to Pallavi",
                slots={"element_id": "elem_24"},
            )
        )

        self.assertTrue(result.ok)
        payload = json.loads(result.message)
        self.assertEqual(payload["type"], "peekaboo_action")
        self.assertEqual(payload["action"], "click_ui")
        self.assertEqual(payload["clicked_element"], "Sent to Pallavi")
        self.assertEqual(payload["element_id"], "elem_24")
        self.assertEqual(payload["snapshot"], "snap-1")
        self.assertNotIn("debug_logs", payload)

    def test_click_ui_retries_by_target_when_snapshot_is_stale(self):
        stale = (
            b'{"success":false,"error":{"code":"SNAPSHOT_STALE",'
            b'"message":"Snapshot is stale"}}'
        )
        first_click = (
            "peekaboo",
            "click",
            "--on",
            "elem_6",
            "--app",
            "Brave Browser",
            "--snapshot",
            "snap-1",
            "--foreground",
            "--json",
        )
        runner = FakeRunner(failures={first_click: (1, stale)})
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {
                            "tool": "click_ui",
                            "args": {
                                "target": "New tab",
                                "element_id": "elem_6",
                                "snapshot": "snap-1",
                                "app": "brave",
                            },
                        }
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(
            [argv for argv, _ in runner.calls],
            [
                list(first_click),
                [
                    "peekaboo",
                    "click",
                    "New tab",
                    "--app",
                    "Brave Browser",
                    "--foreground",
                    "--json",
                ],
            ],
        )

    def test_click_ui_retries_latest_when_snapshot_is_not_found(self):
        missing = (
            b'{"success":false,"error":{"code":"SNAPSHOT_NOT_FOUND",'
            b'"message":"Snapshot not found or expired"}}'
        )
        first_click = (
            "peekaboo",
            "click",
            "--on",
            "elem_15",
            "--app",
            "Brave Browser",
            "--snapshot",
            "snap-expired",
            "--foreground",
            "--json",
        )
        runner = FakeRunner(failures={first_click: (1, missing)})
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {
                            "tool": "click_ui",
                            "args": {
                                "element_id": "elem_15",
                                "snapshot": "snap-expired",
                                "app": "brave",
                            },
                        }
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(
            [argv for argv, _ in runner.calls],
            [
                list(first_click),
                [
                    "peekaboo",
                    "click",
                    "--on",
                    "elem_15",
                    "--app",
                    "Brave Browser",
                    "--snapshot",
                    "latest",
                    "--foreground",
                    "--json",
                ],
            ],
        )

    def test_open_obsidian_note_uses_new_note_script(self):
        runner = FakeRunner()
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={
                    "steps": [
                        {"tool": "open_obsidian_note", "args": {"text": "Pranjal"}}
                    ]
                },
            )
        )

        self.assertTrue(result.ok)
        self.assertEqual(len(runner.calls), 1)
        argv, stdin = runner.calls[0]
        self.assertEqual(argv[0], "osascript")
        self.assertEqual(argv[1], "-e")
        self.assertIn('click menu item "New note"', argv[2])
        self.assertEqual(argv[-1], "Pranjal")
        self.assertIsNone(stdin)

    def test_observe_screen_summarizes_peekaboo_json_for_context(self):
        command = ("peekaboo", "see", "--json", "--app", "Brave Browser")
        runner = FakeRunner(
            responses={
                command: (
                    b'{"snapshot_id":"snap-1","elements":[{"id":"B1","label":"New tab"},'
                    b'{"id":"T1","title":"Address and search bar"}]}'
                )
            }
        )
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                slots={"steps": [{"tool": "observe_screen", "args": {"app": "brave"}}]},
            )
        )

        self.assertTrue(result.ok)
        payload = json.loads(result.message)
        self.assertEqual(payload["snapshot"], "snap-1")
        self.assertEqual(payload["elements"][0]["id"], "B1")
        direct = executor.execute(Intent(name="observe_screen", slots={"app": "brave"}))
        self.assertTrue(direct.ok)
        payload = json.loads(direct.message)
        self.assertEqual(payload["type"], "peekaboo_observation")
        self.assertEqual(payload["snapshot"], "snap-1")
        self.assertEqual(
            [element["label"] for element in payload["elements"]],
            ["New tab", "Address and search bar"],
        )
        self.assertIn("relevant_elements", payload)

    def test_observe_screen_adds_screenshot_path_when_enabled(self):
        command = ("peekaboo", "see", "--json", "--app", "Brave Browser")

        class ScreenshotRunner(FakeRunner):
            def __call__(self, argv, *, stdin=None):
                argv_list = list(argv)
                self.calls.append((argv_list, stdin))
                if argv_list and argv_list[0] == "/usr/sbin/screencapture":
                    Path(argv_list[-1]).write_bytes(b"fake-png")
                    return subprocess.CompletedProcess(
                        args=argv_list,
                        returncode=0,
                        stdout=b"",
                        stderr=b"",
                    )
                stdout = self.responses.get(tuple(argv_list), b"")
                return subprocess.CompletedProcess(
                    args=argv_list,
                    returncode=0,
                    stdout=stdout,
                    stderr=b"",
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            runner = ScreenshotRunner(
                responses={
                    command: b'{"snapshot_id":"snap-1","elements":[{"id":"B1","label":"New tab"}]}'
                }
            )
            executor = PeekabooToolExecutor(
                run_command=runner,
                screenshot_dir=temp_dir,
                include_screenshots=True,
            )

            result = executor.execute(
                Intent(
                    name="tool_plan",
                    slots={"steps": [{"tool": "observe_screen", "args": {"app": "brave"}}]},
                )
            )

            self.assertTrue(result.ok)
            payload = json.loads(result.message)
            self.assertEqual(payload["screenshot_mime_type"], "image/png")
            self.assertTrue(Path(payload["screenshot_path"]).exists())
            self.assertEqual(Path(payload["screenshot_path"]).read_bytes(), b"fake-png")
            self.assertEqual(runner.calls[-1][0][0], "/usr/sbin/screencapture")

    def test_observe_screen_ranks_and_compresses_relevant_elements(self):
        command = ("peekaboo", "see", "--json", "--app", "WhatsApp")
        runner = FakeRunner(
            responses={
                command: json.dumps(
                    {
                        "snapshot_id": "snap-whatsapp",
                        "elements": [
                            {
                                "id": "elem_16",
                                "label": "\u200eNew Chat",
                                "role": "button",
                                "bounds": {"x": 401, "y": 43, "width": 32, "height": 32},
                            },
                            {
                                "id": "elem_21",
                                "label": (
                                    "\u200eYour message, keshav@aiboomi.org, "
                                    "20Juneat10:59 PM, \u200eSent to Nelson, "
                                    "\u200eSent, \u200ePinned"
                                ),
                                "role": "button",
                                "bounds": {"x": 68, "y": 125, "width": 375, "height": 68},
                            },
                            {
                                "id": "elem_22",
                                "label": (
                                    "\u200eYour message, whats happening, "
                                    "20Juneat11:53 PM, \u200eSent to Pallavi, "
                                    "\u200eDelivered, \u200ePinned"
                                ),
                                "role": "button",
                                "bounds": {"x": 68, "y": 193, "width": 375, "height": 68},
                            },
                        ],
                    }
                ).encode("utf-8")
            }
        )
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                raw_text="open whatsapp and text hi to pallavi",
                slots={"steps": [{"tool": "observe_screen", "args": {"app": "WhatsApp"}}]},
            )
        )

        self.assertTrue(result.ok)
        payload = json.loads(result.message)
        self.assertEqual(payload["snapshot"], "snap-whatsapp")
        self.assertEqual(payload["relevant_elements"][0]["id"], "elem_22")
        self.assertEqual(payload["relevant_elements"][0]["label"], "Sent to Pallavi")
        self.assertEqual(payload["relevant_elements"][0]["matched_terms"], ["pallavi"])
        self.assertNotIn("whats happening", payload["relevant_elements"][0]["label"])

    def test_observe_screen_adds_input_candidates_without_task_hints(self):
        command = ("peekaboo", "see", "--json", "--app", "Slack")
        runner = FakeRunner(
            responses={
                command: json.dumps(
                    {
                        "snapshot_id": "snap-slack",
                        "elements": [
                            {
                                "id": "elem_1",
                                "label": "Pranjal (DM) - Proximity - Slack",
                                "role": "group",
                                "bounds": {"x": 156, "y": 108, "width": 1200, "height": 800},
                            },
                            {
                                "id": "elem_2",
                                "label": "Message Pranjal",
                                "role": "text field",
                                "bounds": {"x": 220, "y": 850, "width": 900, "height": 44},
                            },
                            {
                                "id": "elem_3",
                                "label": "Slack",
                                "role": "menu",
                                "bounds": {"x": 44, "y": 0, "width": 56, "height": 33},
                            },
                        ],
                    }
                ).encode("utf-8")
            }
        )
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(
            Intent(
                name="tool_plan",
                raw_text="open slack and send Hi to Pranjal",
                slots={"steps": [{"tool": "observe_screen", "args": {"app": "Slack"}}]},
            )
        )

        self.assertTrue(result.ok)
        payload = json.loads(result.message)
        self.assertNotIn("task_hints", payload)
        root = next(element for element in payload["elements"] if element["id"] == "elem_1")
        self.assertFalse(root["clickable"])
        self.assertEqual(root["ui_kind"], "root_container")
        self.assertEqual(payload["input_candidates"][0]["id"], "elem_2")
        self.assertEqual(payload["input_candidates"][0]["label"], "Message Pranjal")
        self.assertIn("role priority", payload["compression"]["ranking"])

    def test_observe_screen_launches_app_and_retries_when_window_is_missing(self):
        observe = ("peekaboo", "see", "--json", "--app", "Brave Browser")
        window_missing = (
            b'{"success":false,"error":{"code":"WINDOW_NOT_FOUND",'
            b'"message":"App is running but has no windows"}}'
        )
        runner = FakeRunner(
            failures={observe: (1, window_missing)},
            responses={observe: b'{"snapshot_id":"snap-2","elements":[{"id":"B1","label":"New tab"}]}'},
        )

        class OnceFailRunner(FakeRunner):
            def __call__(self, argv, *, stdin=None):
                argv_list = list(argv)
                if tuple(argv_list) == observe and not any(call[0] == argv_list for call in self.calls):
                    self.calls.append((argv_list, stdin))
                    return subprocess.CompletedProcess(
                        args=argv_list,
                        returncode=1,
                        stdout=b"",
                        stderr=window_missing,
                    )
                return super().__call__(argv, stdin=stdin)

        runner = OnceFailRunner(responses=runner.responses)
        executor = PeekabooToolExecutor(run_command=runner)

        result = executor.execute(Intent(name="observe_screen", slots={"app": "brave"}))

        self.assertTrue(result.ok)
        self.assertEqual(
            [argv for argv, _ in runner.calls],
            [
                ["peekaboo", "see", "--json", "--app", "Brave Browser"],
                [
                    "peekaboo",
                    "app",
                    "launch",
                    "Brave Browser",
                    "--wait-until-ready",
                    "--json",
                ],
                ["peekaboo", "see", "--json", "--app", "Brave Browser"],
            ],
        )


if __name__ == "__main__":
    unittest.main()
