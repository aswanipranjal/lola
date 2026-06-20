"""Tool execution backends for computer control."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Sequence
from typing import Any, Protocol
from urllib.parse import urlparse

from .events import Intent, ToolResult


_GENERIC_UI_LABELS = {
    "button",
    "group",
    "image",
    "link",
    "menu item",
    "other",
    "text",
}

_QUERY_STOPWORDS = {
    "a",
    "an",
    "and",
    "app",
    "can",
    "could",
    "for",
    "from",
    "in",
    "it",
    "me",
    "my",
    "of",
    "on",
    "open",
    "please",
    "the",
    "to",
    "with",
    "you",
}


class ToolExecutor(Protocol):
    def execute(self, intent: Intent) -> ToolResult:
        """Execute a parsed intent."""


RunCommand = Callable[..., "subprocess.CompletedProcess[bytes]"]


def _default_run_command(
    argv: Sequence[str], *, stdin: bytes | None = None
) -> "subprocess.CompletedProcess[bytes]":
    return subprocess.run(
        list(argv),
        input=stdin,
        capture_output=True,
        check=False,
    )


class DryRunToolExecutor:
    def execute(self, intent: Intent) -> ToolResult:
        if intent.name == "tool_plan":
            steps = intent.slots.get("steps", [])
            if isinstance(steps, list):
                plan = " -> ".join(_format_plan_step(step) for step in steps)
            else:
                plan = str(steps)
            return ToolResult(
                ok=True,
                message=f"dry-run plan: {plan}",
                intent=intent,
            )
        return ToolResult(
            ok=True,
            message=f"dry-run: {intent.name} {intent.slots}",
            intent=intent,
        )


class AppleScriptToolExecutor:
    """macOS automation via osascript.

    Accessibility permissions are required for UI events such as keystrokes.
    App activation works when the target app is installed and visible to macOS.
    """

    def __init__(self, run_command: RunCommand | None = None) -> None:
        self._run_command = run_command or _default_run_command

    def execute(self, intent: Intent) -> ToolResult:
        if intent.name == "tool_plan":
            return _execute_plan(intent, self._dispatch)
        return self._dispatch(intent.name, intent.slots, intent)

    def _dispatch(self, tool: str, args: dict[str, Any], intent: Intent) -> ToolResult:
        if tool == "open_app":
            app = _required_string(args, "app")
            if app is None:
                return _bad_args(tool, "app must be a non-empty string", intent)
            return self._open_app(app, intent)
        if tool == "open_brave_browser":
            return self._open_app("Brave Browser", intent)
        if tool == "open_tab":
            url = _required_string(args, "url")
            if url is None:
                return _bad_args(tool, "url must be a non-empty string", intent)
            browser = _optional_string(args, "browser")
            return self._open_url(url, intent, browser=browser, success=f"opened {url}")
        if tool == "open_gmail":
            return self._open_url(
                "https://mail.google.com",
                intent,
                browser="Brave Browser",
                success="opened gmail",
            )
        if tool == "type_text":
            text = _required_string(args, "text")
            if text is None:
                return _bad_args(tool, "text must be a non-empty string", intent)
            return self._type_text(text, intent)
        if tool == "open_obsidian_note":
            text = args.get("text")
            return self._open_obsidian_note(str(text) if text else None, intent)
        if tool == "dictate_append":
            text = _required_string(args, "text")
            if text is None:
                return _bad_args(tool, "text must be a non-empty string", intent)
            return self._dictate_append(text, intent)
        if tool == "click":
            return ToolResult(
                ok=False,
                message="click requires a screen target resolver; use Talon or UI inspection next",
                intent=intent,
            )
        if tool == "noop":
            return ToolResult(ok=True, message="wake word heard", intent=intent)
        return ToolResult(ok=False, message=f"unknown tool: {tool}", intent=intent)

    def _open_app(self, app: str, intent: Intent) -> ToolResult:
        return self._invoke(["/usr/bin/open", "-a", _resolve_app(app)], intent, success=f"opened {app}")

    def _open_url(
        self,
        url: str,
        intent: Intent,
        *,
        browser: str | None,
        success: str,
    ) -> ToolResult:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ToolResult(
                ok=False,
                message=f"invalid url for open_tab: {url}",
                intent=intent,
            )

        argv = ["/usr/bin/open"]
        if browser:
            argv.extend(["-a", _resolve_app(browser)])
        argv.append(url)
        return self._invoke(argv, intent, success=success)

    def _type_text(self, text: str, intent: Intent) -> ToolResult:
        copy_error = self._set_clipboard(text, intent)
        if copy_error is not None:
            return copy_error
        return self._osascript(
            'tell application "System Events" to keystroke "v" using command down',
            intent,
            success="typed text",
        )

    def _open_obsidian_note(self, text: str | None, intent: Intent) -> ToolResult:
        argv: list[str] = ["osascript", "-e", _OBSIDIAN_NEW_NOTE_SCRIPT]
        if text:
            argv.append(text)
        return self._invoke(argv, intent, success="opened new obsidian note")

    def _dictate_append(self, text: str, intent: Intent) -> ToolResult:
        copy_error = self._set_clipboard(text, intent)
        if copy_error is not None:
            return copy_error
        return self._osascript(
            _OBSIDIAN_PASTE_SCRIPT,
            intent,
            success="appended dictation",
        )

    def _set_clipboard(self, text: str, intent: Intent) -> ToolResult | None:
        result = self._run_command(["pbcopy"], stdin=text.encode("utf-8"))
        if result.returncode != 0:
            stderr = _decode(result.stderr)
            return ToolResult(
                ok=False,
                message=f"pbcopy failed: {stderr or 'unknown error'}",
                intent=intent,
            )
        return None

    def _osascript(self, script: str, intent: Intent, success: str) -> ToolResult:
        return self._invoke(["osascript", "-e", script], intent, success=success)

    def _invoke(self, argv: list[str], intent: Intent, success: str) -> ToolResult:
        result = self._run_command(argv)
        if result.returncode != 0:
            stderr = _decode(result.stderr)
            stdout = _decode(result.stdout)
            message = stderr or stdout or "command failed"
            return ToolResult(ok=False, message=message, intent=intent)
        return ToolResult(ok=True, message=success, intent=intent)


class PeekabooToolExecutor:
    """macOS UI automation through the local Peekaboo CLI."""

    def __init__(self, run_command: RunCommand | None = None) -> None:
        self._run_command = run_command or _default_run_command

    def execute(self, intent: Intent) -> ToolResult:
        if intent.name == "tool_plan":
            return _execute_plan(intent, self._dispatch)
        return self._dispatch(intent.name, intent.slots, intent)

    def _dispatch(self, tool: str, args: dict[str, Any], intent: Intent) -> ToolResult:
        if tool == "open_app":
            app = _required_string(args, "app")
            if app is None:
                return _bad_args(tool, "app must be a non-empty string", intent)
            return self._open_app(app, intent)
        if tool == "open_brave_browser":
            return self._open_app("Brave Browser", intent)
        if tool == "open_tab":
            url = _required_string(args, "url")
            if url is None:
                return _bad_args(tool, "url must be a non-empty string", intent)
            browser = _optional_string(args, "browser")
            return self._open_url(url, intent, browser=browser, success=f"opened {url}")
        if tool == "open_gmail":
            return self._open_url(
                "https://mail.google.com",
                intent,
                browser="Brave Browser",
                success="opened gmail",
            )
        if tool == "observe_screen":
            app = _optional_string(args, "app")
            return self._observe_screen(intent, app=app)
        if tool in {"click", "click_ui"}:
            return self._click_ui(tool, args, intent)
        if tool == "press_hotkey":
            keys = _required_string(args, "keys")
            if keys is None:
                return _bad_args(tool, "keys must be a non-empty string", intent)
            app = _optional_string(args, "app")
            return self._hotkey(keys, intent, app=app)
        if tool == "type_text":
            text = _required_string(args, "text")
            if text is None:
                return _bad_args(tool, "text must be a non-empty string", intent)
            app = _optional_string(args, "app")
            return self._paste(text, intent, app=app, success="typed text")
        if tool == "open_obsidian_note":
            text = _optional_string(args, "text")
            return self._open_obsidian_note(text, intent)
        if tool == "dictate_append":
            text = _required_string(args, "text")
            if text is None:
                return _bad_args(tool, "text must be a non-empty string", intent)
            return self._paste(text, intent, app=None, success="appended dictation")
        if tool == "noop":
            return ToolResult(ok=True, message="wake word heard", intent=intent)
        return ToolResult(ok=False, message=f"unknown tool: {tool}", intent=intent)

    def _open_app(self, app: str, intent: Intent) -> ToolResult:
        result = self._invoke(
            [
                "peekaboo",
                "app",
                "launch",
                _resolve_app(app),
                "--wait-until-ready",
                "--json",
            ],
            intent,
            success=f"opened {app}",
        )
        return _compact_peekaboo_action_result(result, action="open_app", query=intent.raw_text)

    def _open_url(
        self,
        url: str,
        intent: Intent,
        *,
        browser: str | None,
        success: str,
    ) -> ToolResult:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return ToolResult(
                ok=False,
                message=f"invalid url for open_tab: {url}",
                intent=intent,
            )

        argv = ["peekaboo", "open", url, "--wait-until-ready", "--json"]
        if browser:
            argv.extend(["--app", _resolve_app(browser)])
        return self._invoke(argv, intent, success=success)

    def _observe_screen(self, intent: Intent, *, app: str | None) -> ToolResult:
        argv = ["peekaboo", "see", "--json"]
        if app:
            argv.extend(["--app", _resolve_app(app)])
        result = self._invoke(argv, intent, success="observed screen")
        if not result.ok and app and _peekaboo_error_code(result.message) == "WINDOW_NOT_FOUND":
            opened = self._open_app(app, intent)
            if not opened.ok:
                return opened
            result = self._invoke(argv, intent, success="observed screen")
        if not result.ok:
            return result
        observation = _parse_json_output(result.message)
        if observation is None:
            return result
        return ToolResult(
            ok=True,
            message=_summarize_peekaboo_observation(
                observation,
                query=intent.raw_text,
                app=app,
            ),
            intent=intent,
        )

    def _click_ui(self, tool: str, args: dict[str, Any], intent: Intent) -> ToolResult:
        element_id = _optional_string(args, "element_id") or _optional_string(args, "id")
        target = _optional_string(args, "target")
        if element_id is None and target is None:
            return _bad_args(tool, "element_id or target must be a non-empty string", intent)

        argv = ["peekaboo", "click"]
        if element_id:
            argv.extend(["--on", element_id])
        else:
            argv.append(target or "")

        app = _optional_string(args, "app")
        snapshot = _optional_string(args, "snapshot")
        if app:
            argv.extend(["--app", _resolve_app(app)])
        if snapshot:
            argv.extend(["--snapshot", snapshot])
        argv.extend(["--foreground", "--json"])
        label = element_id or target
        result = self._invoke(argv, intent, success=f"clicked {label}")
        if (
            not result.ok
            and target
            and _peekaboo_error_code(result.message) == "SNAPSHOT_STALE"
        ):
            retry = ["peekaboo", "click", target]
            if app:
                retry.extend(["--app", _resolve_app(app)])
            retry.extend(["--foreground", "--json"])
            result = self._invoke(retry, intent, success=f"clicked {target}")
        return _compact_peekaboo_action_result(result, action="click_ui", query=intent.raw_text)

    def _hotkey(self, keys: str, intent: Intent, *, app: str | None) -> ToolResult:
        argv = ["peekaboo", "hotkey", keys, "--foreground", "--json"]
        if app:
            argv.extend(["--app", _resolve_app(app)])
        result = self._invoke(argv, intent, success=f"pressed hotkey {keys}")
        return _compact_peekaboo_action_result(result, action="press_hotkey", query=intent.raw_text)

    def _paste(self, text: str, intent: Intent, *, app: str | None, success: str) -> ToolResult:
        argv = ["peekaboo", "paste", "--text", text, "--foreground", "--json"]
        if app:
            argv.extend(["--app", _resolve_app(app)])
        result = self._invoke(argv, intent, success=success)
        return _compact_peekaboo_action_result(result, action="type_text", query=intent.raw_text)

    def _open_obsidian_note(self, text: str | None, intent: Intent) -> ToolResult:
        opened = self._open_app("Obsidian", intent)
        if not opened.ok or text is None:
            return opened
        return self._paste(text, intent, app="Obsidian", success="opened new obsidian note")

    def _invoke(self, argv: list[str], intent: Intent, success: str) -> ToolResult:
        result = self._run_command(argv)
        if result.returncode != 0:
            stderr = _decode(result.stderr)
            stdout = _decode(result.stdout)
            message = stderr or stdout or "command failed"
            return ToolResult(ok=False, message=message, intent=intent)
        stdout = _decode(result.stdout)
        return ToolResult(ok=True, message=stdout or success, intent=intent)


_OBSIDIAN_NEW_NOTE_SCRIPT = """\
on run argv
    if (count of argv) > 0 then
        set the clipboard to (item 1 of argv) as text
    end if
    tell application "Obsidian" to activate
    delay 1.0
    tell application "System Events"
        tell process "Obsidian"
            repeat 20 times
                if (count of windows) > 0 then exit repeat
                delay 0.1
            end repeat
            click menu item "New note" of menu "File" of menu bar 1
            delay 0.4
            if (count of argv) > 0 then
                keystroke "v" using command down
            end if
        end tell
    end tell
end run
"""


_OBSIDIAN_PASTE_SCRIPT = """\
tell application "Obsidian" to activate
delay 0.1
tell application "System Events" to keystroke "v" using command down
"""


DispatchTool = Callable[[str, dict[str, Any], Intent], ToolResult]


def _execute_plan(intent: Intent, dispatch: DispatchTool) -> ToolResult:
    steps = intent.slots.get("steps", [])
    if not isinstance(steps, list):
        return ToolResult(ok=False, message="tool_plan.steps must be a list", intent=intent)

    executed: list[str] = []
    last_result: ToolResult | None = None
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            return ToolResult(
                ok=False,
                message=f"step {index} is not an object",
                intent=intent,
            )
        tool = step.get("tool")
        args = step.get("args") or {}
        if not isinstance(tool, str):
            return ToolResult(ok=False, message=f"step {index} missing tool name", intent=intent)
        if not isinstance(args, dict):
            return ToolResult(ok=False, message=f"step {index} args must be an object", intent=intent)

        result = dispatch(tool, args, intent)
        if not result.ok:
            ran = " -> ".join(executed) if executed else "<none>"
            return ToolResult(
                ok=False,
                message=f"plan aborted at {tool}: {result.message} (ran: {ran})",
                intent=intent,
            )
        executed.append(tool)
        last_result = result

    if not executed:
        return ToolResult(ok=True, message="empty plan", intent=intent)
    if len(executed) == 1 and last_result is not None:
        return ToolResult(ok=True, message=last_result.message, intent=intent)
    return ToolResult(ok=True, message=f"ran: {' -> '.join(executed)}", intent=intent)


def _decode(value: bytes | None) -> str:
    if not value:
        return ""
    return value.decode("utf-8", "replace").strip()


def _required_string(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _optional_string(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _bad_args(tool: str, message: str, intent: Intent) -> ToolResult:
    return ToolResult(ok=False, message=f"bad args for {tool}: {message}", intent=intent)


def _resolve_app(app: str) -> str:
    known = {
        "brave": "Brave Browser",
        "brave browser": "Brave Browser",
        "chrome": "Google Chrome",
        "google chrome": "Google Chrome",
        "safari": "Safari",
    }
    return known.get(" ".join(app.casefold().split()), app)


def _escape_applescript(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _format_plan_step(step: object) -> str:
    if not isinstance(step, dict):
        return str(step)
    tool = step.get("tool", "unknown")
    args = step.get("args", {})
    if not isinstance(args, dict) or not args:
        return f"{tool}()"
    args_text = ", ".join(f"{key}={value!r}" for key, value in sorted(args.items()))
    return f"{tool}({args_text})"


def _parse_json_output(value: str) -> Any | None:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _peekaboo_error_code(message: str) -> str | None:
    payload = _parse_json_output(message)
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    return code if isinstance(code, str) else None


def _summarize_peekaboo_observation(
    observation: Any,
    *,
    query: str | None = None,
    app: str | None = None,
) -> str:
    snapshot = _find_first_key(observation, ("snapshot_id", "snapshotId", "snapshot", "id"))
    raw_elements = _collect_ui_elements(observation, limit=80)
    query_tokens = _query_tokens(query or "")
    task_hints = _build_observation_task_hints(query or "", raw_elements, query_tokens, app=app)
    ranked_elements = _rank_ui_elements(raw_elements, query_tokens)
    elements = [
        _compress_ui_element(element, query_tokens)
        for element in ranked_elements[:20]
        if _should_keep_element(element)
    ]
    relevant_elements = [
        _compress_ui_element(element, query_tokens)
        for element in ranked_elements
        if element.get("_score", 0) > 0
    ][:8]
    payload: dict[str, Any] = {
        "type": "peekaboo_observation",
        "snapshot": snapshot if isinstance(snapshot, str) and snapshot else None,
        "app": app,
        "query": query,
        "compression": {
            "input_elements": len(raw_elements),
            "returned_elements": len(elements),
            "relevant_elements": len(relevant_elements),
            "ranking": (
                "query-token overlap, regex task hints, role priority, "
                "and visible-control usefulness"
            ),
        },
        "task_hints": task_hints,
        "relevant_elements": relevant_elements,
        "elements": elements,
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def _summarize_peekaboo_observation_for_log(observation: Any) -> str:
    snapshot = _find_first_key(observation, ("snapshot_id", "snapshotId", "snapshot", "id"))
    elements = _collect_ui_elements(observation, limit=12)
    labels = [element["label"] for element in elements if element.get("label")]
    parts = ["observed screen"]
    if isinstance(snapshot, str) and snapshot:
        parts.append(f"snapshot={snapshot}")
    if labels:
        parts.append("visible=" + ", ".join(labels))
    return "; ".join(parts)


def _compact_peekaboo_action_result(
    result: ToolResult,
    *,
    action: str,
    query: str | None = None,
) -> ToolResult:
    if not result.ok:
        return result
    payload = _parse_json_output(result.message)
    if not isinstance(payload, dict):
        return result

    data = payload.get("data")
    if not isinstance(data, dict):
        data = {}

    query_tokens = _query_tokens(query or "")
    compact: dict[str, Any] = {
        "type": "peekaboo_action",
        "action": action,
        "success": bool(payload.get("success", True)),
    }

    app = data.get("targetApp") or data.get("app_name")
    if isinstance(app, str) and app:
        compact["app"] = app
    app_action = data.get("action")
    if isinstance(app_action, str) and app_action:
        compact["app_action"] = app_action

    clicked_element = data.get("clickedElement")
    if isinstance(clicked_element, str) and clicked_element:
        compact["clicked_element"] = _compress_label(clicked_element, query_tokens)

    target_point = data.get("targetPoint")
    if isinstance(target_point, dict):
        element_id = target_point.get("elementId")
        snapshot_id = target_point.get("snapshotId")
        if isinstance(element_id, str) and element_id:
            compact["element_id"] = element_id
        if isinstance(snapshot_id, str) and snapshot_id:
            compact["snapshot"] = snapshot_id

    return ToolResult(
        ok=result.ok,
        message=json.dumps(compact, ensure_ascii=True, separators=(",", ":")),
        intent=result.intent,
    )


def _find_first_key(value: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(value, dict):
        for key in keys:
            if key in value:
                return value[key]
        for child in value.values():
            found = _find_first_key(child, keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_first_key(child, keys)
            if found is not None:
                return found
    return None


def _collect_ui_elements(value: Any, *, limit: int) -> list[dict[str, Any]]:
    label_keys = (
        "title",
        "label",
        "name",
        "text",
        "value",
        "description",
        "accessibilityLabel",
        "accessibilityDescription",
    )
    id_keys = ("id", "element_id", "elementId", "peekaboo_id", "peekabooId")
    role_keys = ("role", "type", "subrole")
    elements: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str]] = set()
    for element in _walk_dicts(value):
        label = _first_clean_string(element, label_keys)
        element_id = _first_clean_string(element, id_keys)
        if label is None:
            continue
        item: dict[str, Any] = {"label": label}
        if element_id:
            item["id"] = element_id
        role = _first_clean_string(element, role_keys)
        if role:
            item["role"] = role
        bounds = element.get("bounds") or element.get("frame")
        if isinstance(bounds, dict):
            clean_bounds = {
                key: bounds[key]
                for key in ("x", "y", "width", "height")
                if isinstance(bounds.get(key), int | float)
            }
            if _is_zero_sized_bounds(clean_bounds):
                continue
            item["bounds"] = clean_bounds
        if not element_id and "role" not in item and "bounds" not in item:
            continue
        identity = (element_id, label)
        if identity in seen:
            continue
        seen.add(identity)
        elements.append(item)
        if len(elements) >= limit:
            return elements
    return elements


def _rank_ui_elements(
    elements: list[dict[str, Any]],
    query_tokens: set[str],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for index, element in enumerate(elements):
        item = dict(element)
        label = str(item.get("label", ""))
        label_tokens = _label_tokens(label)
        matched = sorted(token for token in query_tokens if token in label_tokens)
        fuzzy_matched = sorted(
            token for token in query_tokens if token not in matched and token in label.casefold()
        )

        score = 0
        score += len(matched) * 10
        score += len(fuzzy_matched) * 4
        role = str(item.get("role", "")).casefold()
        if role in {"button", "textfield", "text field", "searchfield", "search field"}:
            score += 2
        if role in {"menu", "menuitem", "menu item"}:
            score += 1
        if _looks_like_root_window(label, item):
            score -= 8
        if _is_generic_label(label) and score == 0:
            score -= 2
        if item.get("id"):
            score += 1
        item["_score"] = score
        item["_order"] = index
        if matched or fuzzy_matched:
            item["_matched_terms"] = matched + fuzzy_matched
        ranked.append(item)

    return sorted(
        ranked,
        key=lambda element: (-int(element.get("_score", 0)), int(element.get("_order", 0))),
    )


def _build_observation_task_hints(
    query: str,
    elements: list[dict[str, Any]],
    query_tokens: set[str],
    *,
    app: str | None = None,
) -> dict[str, Any]:
    hints: dict[str, Any] = {"intent_family": _query_intent_family(query)}
    message = _extract_message_text(query)
    if message:
        hints["message_text"] = message
    recipient = _extract_recipient(query)
    if recipient:
        hints["recipient"] = recipient

    if recipient:
        recipient_matches = _matching_elements(elements, _label_tokens(recipient), query_tokens)
        if recipient_matches:
            hints["recipient_candidates"] = recipient_matches[:5]
        active = _active_context_candidate(recipient_matches)
        if active is not None:
            hints["active_context"] = active
        elif _is_slack_observation(app, elements):
            hints["navigation_hint"] = {
                "reason": "requested recipient is not visible in the current Slack observation",
                "suggested_steps": [
                    {"tool": "press_hotkey", "args": {"keys": "cmd+k", "app": "Slack"}},
                    {"tool": "type_text", "args": {"text": recipient, "app": "Slack"}},
                    {"tool": "press_hotkey", "args": {"keys": "enter", "app": "Slack"}},
                    {"tool": "observe_screen", "args": {"app": "Slack"}},
                ],
            }

    input_candidates = [
        _compress_ui_element(element, query_tokens)
        for element in elements
        if _looks_like_text_input(element)
    ][:5]
    if input_candidates:
        hints["input_candidates"] = input_candidates

    return hints


def _is_slack_observation(app: str | None, elements: list[dict[str, Any]]) -> bool:
    if isinstance(app, str) and app.casefold() == "slack":
        return True
    return any("slack" in str(element.get("label", "")).casefold() for element in elements[:20])


def _query_intent_family(query: str) -> str | None:
    normalized = query.casefold()
    if re.search(r"\b(send|text|message|dm|write)\b", normalized):
        return "send_message"
    if re.search(r"\b(play|listen)\b", normalized):
        return "play_media"
    if re.search(r"\b(search|find)\b", normalized):
        return "search"
    return None


def _extract_message_text(query: str) -> str | None:
    patterns = (
        r"\b(?:send|text|message|dm|write)\s+(?P<message>.+?)\s+\bto\b\s+(?P<recipient>.+)$",
        r"\bto\b\s+(?P<recipient>.+?)\s+(?:send|text|message|dm|write)\s+(?P<message>.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match is None:
            continue
        message = _clean_extracted_phrase(match.group("message"))
        return message or None
    return None


def _extract_recipient(query: str) -> str | None:
    patterns = (
        r"\b(?:send|text|message|dm|write)\s+.+?\s+\bto\b\s+(?P<recipient>.+)$",
        r"\bto\b\s+(?P<recipient>.+?)\s+(?:send|text|message|dm|write)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match is None:
            continue
        recipient = _clean_extracted_phrase(match.group("recipient"))
        if recipient:
            return recipient
    return None


def _clean_extracted_phrase(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip(" \t\r\n.,!?;:\"'")).strip()


def _matching_elements(
    elements: list[dict[str, Any]],
    target_tokens: set[str],
    query_tokens: set[str],
) -> list[dict[str, Any]]:
    if not target_tokens:
        return []
    matches: list[dict[str, Any]] = []
    for element in elements:
        label = str(element.get("label", ""))
        label_tokens = _label_tokens(label)
        overlap = sorted(token for token in target_tokens if token in label_tokens)
        if not overlap:
            continue
        item = dict(element)
        item["_matched_terms"] = overlap
        score = len(overlap) * 10
        role = str(item.get("role", "")).casefold()
        if role in {"button", "checkbox", "menuitem", "menu item"}:
            score += 3
        if _looks_like_root_window(label, item):
            score -= 6
        if item.get("id"):
            score += 1
        item["_score"] = score
        matches.append(_compress_ui_element(item, query_tokens | target_tokens))
    return sorted(matches, key=lambda item: -int(item.get("score", 0)))


def _active_context_candidate(elements: list[dict[str, Any]]) -> dict[str, Any] | None:
    for element in elements:
        label = str(element.get("label", ""))
        role = str(element.get("role", "")).casefold()
        if role in {"group", "other", "window"} and re.search(r"\b(dm|chat|conversation)\b", label, re.IGNORECASE):
            return {
                "label": _compress_label(label, _label_tokens(label)),
                "reason": "screen title or main container matches requested recipient",
            }
    return None


def _looks_like_text_input(element: dict[str, Any]) -> bool:
    role = str(element.get("role", "")).casefold()
    label = str(element.get("label", "")).casefold()
    if role in {"textfield", "text field", "searchfield", "search field", "textarea"}:
        return True
    return bool(re.search(r"\b(message|compose|reply|search|type|write)\b", label))


def _looks_like_root_window(label: str, element: dict[str, Any]) -> bool:
    role = str(element.get("role", "")).casefold()
    if role not in {"group", "other", "window"}:
        return False
    bounds = element.get("bounds")
    if not isinstance(bounds, dict):
        return False
    width = bounds.get("width")
    height = bounds.get("height")
    return isinstance(width, int | float) and isinstance(height, int | float) and width >= 800 and height >= 500


def _compress_ui_element(
    element: dict[str, Any],
    query_tokens: set[str],
) -> dict[str, Any]:
    compressed: dict[str, Any] = {"label": _compress_label(str(element["label"]), query_tokens)}
    for key in ("id", "role", "bounds"):
        if key in element:
            compressed[key] = element[key]
    matched_terms = element.get("_matched_terms")
    if isinstance(matched_terms, list) and matched_terms:
        compressed["matched_terms"] = [
            term for term in matched_terms if isinstance(term, str)
        ][:5]
    score = element.get("_score")
    if isinstance(score, int | float) and score > 0:
        compressed["score"] = score
    return compressed


def _compress_label(label: str, query_tokens: set[str], *, max_length: int = 140) -> str:
    clean = _clean_label_text(label)
    parts = [part.strip() for part in clean.split(",") if part.strip()]
    matching_parts = [
        part
        for part in parts
        if any(token in part.casefold() for token in query_tokens)
    ]
    if matching_parts and (len(parts) > 3 or len(clean) > max_length):
        joined = ", ".join(matching_parts[:3])
        if len(joined) <= max_length:
            return joined
        clean = joined

    if len(clean) <= max_length:
        return clean

    first_match = _first_token_position(clean, query_tokens)
    if first_match is None:
        return clean[: max_length - 1].rstrip() + "..."

    start = max(0, first_match - 40)
    end = min(len(clean), start + max_length - 3)
    window = clean[start:end].strip()
    if start > 0:
        window = "..." + window
    if end < len(clean):
        window = window.rstrip() + "..."
    return window


def _should_keep_element(element: dict[str, Any]) -> bool:
    score = element.get("_score", 0)
    if isinstance(score, int | float) and score > 0:
        return True
    return not _is_generic_label(str(element.get("label", "")))


def _query_tokens(query: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", query.casefold())
        if len(token) >= 3 and token not in _QUERY_STOPWORDS
    }


def _label_tokens(label: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", label.casefold()))


def _is_generic_label(label: str) -> bool:
    return _clean_label_text(label).casefold() in _GENERIC_UI_LABELS


def _is_zero_sized_bounds(bounds: dict[str, Any]) -> bool:
    width = bounds.get("width")
    height = bounds.get("height")
    return isinstance(width, int | float) and isinstance(height, int | float) and (
        width <= 0 or height <= 0
    )


def _first_token_position(label: str, query_tokens: set[str]) -> int | None:
    folded = label.casefold()
    positions = [folded.find(token) for token in query_tokens if folded.find(token) >= 0]
    if not positions:
        return None
    return min(positions)


def _first_clean_string(element: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = element.get(key)
        if not isinstance(value, str):
            continue
        cleaned = _clean_label_text(value)
        if cleaned:
            return cleaned
    return None


def _clean_label_text(value: str) -> str:
    without_direction_marks = "".join(
        character
        for character in value
        if character not in {"\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e"}
    )
    return " ".join(without_direction_marks.split())


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)
