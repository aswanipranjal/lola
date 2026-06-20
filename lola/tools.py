"""Tool execution backends for computer control."""

from __future__ import annotations

import subprocess
from typing import Protocol

from .events import Intent, ToolResult


class ToolExecutor(Protocol):
    def execute(self, intent: Intent) -> ToolResult:
        """Execute a parsed intent."""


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

    def execute(self, intent: Intent) -> ToolResult:
        if intent.name == "open_app":
            return self._open_app(str(intent.slots["app"]), intent)
        if intent.name == "type_text":
            return self._type_text(str(intent.slots["text"]), intent)
        if intent.name == "click":
            return ToolResult(
                ok=False,
                message="click requires a screen target resolver; use Talon or UI inspection next",
                intent=intent,
            )
        if intent.name == "noop":
            return ToolResult(ok=True, message="wake word heard", intent=intent)
        return ToolResult(ok=False, message=f"unknown intent: {intent.name}", intent=intent)

    def _open_app(self, app: str, intent: Intent) -> ToolResult:
        script = f'tell application "{_escape_applescript(app)}" to activate'
        return self._run_script(script, intent, success=f"opened {app}")

    def _type_text(self, text: str, intent: Intent) -> ToolResult:
        escaped = _escape_applescript(text)
        script = (
            f'set the clipboard to "{escaped}"\n'
            'tell application "System Events" to keystroke "v" using command down'
        )
        return self._run_script(script, intent, success="typed text")

    def _run_script(self, script: str, intent: Intent, success: str) -> ToolResult:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            check=False,
            text=True,
        )
        if result.returncode != 0:
            message = result.stderr.strip() or result.stdout.strip() or "osascript failed"
            return ToolResult(ok=False, message=message, intent=intent)
        return ToolResult(ok=True, message=success, intent=intent)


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
