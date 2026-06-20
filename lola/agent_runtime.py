"""Agent runtime loop for transcript -> plan -> tool execution."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .events import Intent, SpeechSegment, ToolResult
from .intent import IntentParserBackend
from .tools import ToolExecutor


LogFn = Callable[[str], None]


@dataclass(frozen=True)
class ExecutionRecord:
    transcript: str
    intent: str
    steps: tuple[dict[str, Any], ...]
    ok: bool
    message: str


@dataclass
class AgentContext:
    max_items: int = 8
    transcripts: list[str] = field(default_factory=list)
    results: list[ExecutionRecord] = field(default_factory=list)

    def add_transcript(self, text: str) -> None:
        self.transcripts.append(text)
        del self.transcripts[: max(0, len(self.transcripts) - self.max_items)]

    def add_result(self, record: ExecutionRecord) -> None:
        self.results.append(record)
        del self.results[: max(0, len(self.results) - self.max_items)]

    def snapshot(self) -> dict[str, Any]:
        return {
            "recent_transcripts": list(self.transcripts),
            "recent_tool_results": [
                {
                    "transcript": result.transcript,
                    "intent": result.intent,
                    "steps": result.steps,
                    "ok": result.ok,
                    "message": result.message,
                }
                for result in self.results
            ],
        }


class AgentRuntime:
    """One-turn bounded agent loop.

    The runtime owns context and execution history. The planner still produces
    an allowlisted `Intent`, and the executor still owns local side effects.
    """

    def __init__(
        self,
        planner: IntentParserBackend,
        tools: ToolExecutor,
        context: AgentContext | None = None,
        max_steps: int = 1,
        log: LogFn = print,
    ) -> None:
        self._planner = planner
        self._tools = tools
        self._context = context or AgentContext()
        self._max_steps = max(1, max_steps)
        self._log = log

    @property
    def context(self) -> AgentContext:
        return self._context

    def handle_text(self, text: str, *, language: str | None = None) -> ToolResult | None:
        return self.handle_segment(SpeechSegment(text=text, language=language, final=True))

    def handle_segment(self, segment: SpeechSegment) -> ToolResult | None:
        if not segment.final:
            self._log(f"ignored: {segment.text}")
            return None

        self._context.add_transcript(segment.text)
        return self._run_agent_loop(segment)

    def handle_intent(self, intent: Intent) -> ToolResult:
        result = self._execute_intent(intent)
        self._context.add_result(
            ExecutionRecord(
                transcript=intent.raw_text,
                intent=intent.name,
                steps=_intent_steps(intent),
                ok=result.ok,
                message=result.message,
            )
        )
        return result

    def _run_agent_loop(self, segment: SpeechSegment) -> ToolResult | None:
        executed: list[str] = []
        last_result: ToolResult | None = None
        forced_step: dict[str, Any] | None = None
        step_count = 0
        send_message_typed = False
        while step_count < self._max_steps or forced_step is not None:
            if forced_step is not None:
                intent = _single_step_intent(
                    forced_step,
                    raw_text=segment.text,
                    reason="forced_observation_after_visual_action",
                )
                forced_step = None
                if intent is None:
                    continue
                result = self.handle_intent(intent)
                tool_names = _intent_tool_names(intent)
                executed.extend(tool_names)
                step_count += len(tool_names)
                last_result = result
                if not result.ok:
                    return _summarize_loop_result(result, executed)
                send_message_typed = send_message_typed or _types_requested_send_message(
                    intent,
                    active_request=segment.text,
                )
                if step_count < self._max_steps or _can_force_after_budget(intent):
                    forced_step = _forced_step_after(
                        intent,
                        result=result,
                        active_request=segment.text,
                        send_message_typed=send_message_typed,
                    )
                continue

            if step_count >= self._max_steps:
                break

            self._set_planner_context(
                active_request=segment.text,
                step_index=step_count + 1,
                max_steps=self._max_steps,
            )

            intent = self._planner.parse(segment)
            if intent is None:
                if last_result is not None:
                    return _summarize_loop_result(last_result, executed)
                self._log(f"ignored: {segment.text}")
                return None

            if self._is_stop_intent(intent):
                if last_result is not None:
                    return _summarize_loop_result(last_result, executed)
                return self.handle_intent(intent)

            executable_intent = _first_step_intent(intent) if self._max_steps > 1 else intent
            result = self.handle_intent(executable_intent)
            tool_names = _intent_tool_names(executable_intent)
            executed.extend(tool_names)
            step_count += len(tool_names)
            last_result = result
            if self._max_steps == 1:
                return result
            if not result.ok:
                return _summarize_loop_result(result, executed)
            send_message_typed = send_message_typed or _types_requested_send_message(
                executable_intent,
                active_request=segment.text,
            )
            if step_count < self._max_steps or _can_force_after_budget(executable_intent):
                forced_step = _forced_step_after(
                    executable_intent,
                    result=result,
                    active_request=segment.text,
                    send_message_typed=send_message_typed,
                )

        if last_result is None:
            return ToolResult(ok=False, message="unknown command")
        return _summarize_loop_result(last_result, executed)

    def _execute_intent(self, intent: Intent) -> ToolResult:
        if intent.name == "unknown":
            return ToolResult(ok=False, message="unknown command", intent=intent)
        if intent.name == "tool_plan" and intent.slots.get("needs_confirmation"):
            return ToolResult(ok=False, message="unknown command", intent=intent)
        return self._tools.execute(intent)

    def _is_stop_intent(self, intent: Intent) -> bool:
        return intent.name == "unknown" or (
            intent.name == "tool_plan" and bool(intent.slots.get("needs_confirmation"))
        )

    def _set_planner_context(
        self,
        *,
        active_request: str | None = None,
        step_index: int | None = None,
        max_steps: int | None = None,
    ) -> None:
        set_context = getattr(self._planner, "set_context", None)
        if callable(set_context):
            snapshot = self._context.snapshot()
            if active_request is not None and step_index is not None and max_steps is not None:
                snapshot["agent_loop"] = {
                    "active_request": active_request,
                    "remaining_goal": active_request,
                    "step_index": step_index,
                    "max_steps": max_steps,
                    "instruction": (
                        "Choose only the next single tool step. Use recent tool "
                        "results and observations to decide whether the remaining_goal "
                        "is fully satisfied. should_act=false is valid only when the "
                        "entire active_request is done, not when a prerequisite step "
                        "succeeded. Do not treat opening or focusing an app as complete "
                        "when the active request also asks to click, play, search, type, "
                        "select, or otherwise operate inside that app. If an app was "
                        "just opened for a UI task and there is no recent "
                        "peekaboo_observation for it, choose observe_screen for that app next. "
                        "After a click or click_ui result, Lola forces a fresh "
                        "observe_screen before this planner is called again. Use that "
                        "latest observation to verify progress before choosing the next "
                        "action. Do not assume a click focused the intended field unless "
                        "the latest observation supports it."
                    ),
                    "completion_rule": (
                        "A request like 'open Spotify and play In The End' is not complete "
                        "after open_app(Spotify). Continue with observe_screen, then use "
                        "visible UI targets, typing, or hotkeys to search and play."
                    ),
                }
            set_context(snapshot)


def _intent_steps(intent: Intent) -> tuple[dict[str, Any], ...]:
    steps = intent.slots.get("steps")
    if not isinstance(steps, list):
        return ()
    return tuple(step for step in steps if isinstance(step, dict))


def _first_step_intent(intent: Intent) -> Intent:
    if intent.name != "tool_plan":
        return intent
    steps = _intent_steps(intent)
    if len(steps) <= 1:
        return intent
    slots = dict(intent.slots)
    slots["steps"] = [steps[0]]
    slots["truncated_for_agent_loop"] = True
    return Intent(name=intent.name, slots=slots, raw_text=intent.raw_text)


def _single_step_intent(
    step: dict[str, Any],
    *,
    raw_text: str,
    reason: str,
) -> Intent | None:
    tool = step.get("tool")
    args = step.get("args")
    if not isinstance(tool, str) or not isinstance(args, dict):
        return None
    return Intent(
        name="tool_plan",
        slots={
            "intent": reason,
            "confidence": 1.0,
            "steps": [{"tool": tool, "args": args}],
            "needs_confirmation": False,
            "clarifying_question": None,
        },
        raw_text=raw_text,
    )


def _forced_step_after(
    intent: Intent,
    *,
    result: ToolResult,
    active_request: str,
    send_message_typed: bool,
) -> dict[str, Any] | None:
    observation = _forced_observation_after(intent)
    if observation is not None:
        return observation
    message_text = _forced_message_text_after_observation(
        intent,
        result=result,
        active_request=active_request,
        send_message_typed=send_message_typed,
    )
    if message_text is not None:
        return message_text
    return _forced_send_after_text(intent, active_request=active_request)


def _can_force_after_budget(intent: Intent) -> bool:
    if intent.name != "tool_plan":
        return False
    steps = _intent_steps(intent)
    if len(steps) != 1:
        return False
    return steps[0].get("tool") in {"observe_screen", "type_text"}


def _forced_observation_after(intent: Intent) -> dict[str, Any] | None:
    if intent.name != "tool_plan":
        return None
    steps = _intent_steps(intent)
    if len(steps) != 1:
        return None
    step = steps[0]
    if step.get("tool") not in {"click", "click_ui"}:
        return None
    args = step.get("args")
    if not isinstance(args, dict):
        args = {}
    observe_args: dict[str, Any] = {}
    app = args.get("app")
    if isinstance(app, str) and app.strip():
        observe_args["app"] = app
    return {"tool": "observe_screen", "args": observe_args}


def _forced_send_after_text(intent: Intent, *, active_request: str) -> dict[str, Any] | None:
    if not _looks_like_send_message_request(active_request):
        return None
    if intent.name != "tool_plan":
        return None
    steps = _intent_steps(intent)
    if len(steps) != 1:
        return None
    step = steps[0]
    if step.get("tool") != "type_text":
        return None
    args = step.get("args")
    if not isinstance(args, dict):
        args = {}
    hotkey_args: dict[str, Any] = {"keys": "enter"}
    app = args.get("app")
    if isinstance(app, str) and app.strip():
        hotkey_args["app"] = app
    return {"tool": "press_hotkey", "args": hotkey_args}


def _forced_message_text_after_observation(
    intent: Intent,
    *,
    result: ToolResult,
    active_request: str,
    send_message_typed: bool,
) -> dict[str, Any] | None:
    if send_message_typed or not _looks_like_send_message_request(active_request):
        return None
    if intent.name != "tool_plan":
        return None
    steps = _intent_steps(intent)
    if len(steps) != 1 or steps[0].get("tool") != "observe_screen":
        return None

    observation = _parse_observation_result(result.message)
    if observation.get("type") != "peekaboo_observation":
        return None
    hints = observation.get("task_hints")
    if not isinstance(hints, dict):
        return None
    if hints.get("intent_family") != "send_message" or not hints.get("active_context"):
        return None
    message_text = hints.get("message_text")
    if not isinstance(message_text, str) or not message_text.strip():
        return None

    args: dict[str, Any] = {"text": message_text.strip()}
    app = observation.get("app")
    if isinstance(app, str) and app.strip():
        args["app"] = app.strip()
    return {"tool": "type_text", "args": args}


def _parse_observation_result(message: str) -> dict[str, Any]:
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _types_requested_send_message(intent: Intent, *, active_request: str) -> bool:
    message_text = _extract_send_message_text(active_request)
    if message_text is None:
        return False
    if intent.name != "tool_plan":
        return False
    steps = _intent_steps(intent)
    if len(steps) != 1:
        return False
    step = steps[0]
    if step.get("tool") != "type_text":
        return False
    args = step.get("args")
    if not isinstance(args, dict):
        return False
    typed_text = args.get("text")
    return isinstance(typed_text, str) and typed_text.strip().casefold() == message_text.casefold()


def _extract_send_message_text(text: str) -> str | None:
    patterns = (
        r"\b(?:send|text|message|dm|write)\s+(?P<message>.+?)\s+\bto\b\s+(?P<recipient>.+)$",
        r"\bto\b\s+(?P<recipient>.+?)\s+(?:send|text|message|dm|write)\s+(?P<message>.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match is None:
            continue
        message = re.sub(r"\s+", " ", match.group("message").strip(" \t\r\n.,!?;:\"'")).strip()
        if message:
            return message
    return None


def _looks_like_send_message_request(text: str) -> bool:
    return bool(re.search(r"\b(send|message|dm)\b|\btext\b.+\bto\b", text, re.IGNORECASE))


def _intent_tool_names(intent: Intent) -> list[str]:
    if intent.name != "tool_plan":
        return [intent.name]
    return [
        str(step["tool"])
        for step in _intent_steps(intent)
        if isinstance(step.get("tool"), str)
    ]


def _summarize_loop_result(result: ToolResult, executed: list[str]) -> ToolResult:
    if not executed:
        return result
    steps = " -> ".join(executed)
    message = result.message
    if not message.startswith("agent ran:"):
        message = f"agent ran: {steps}; last: {message}"
    return ToolResult(ok=result.ok, message=message, intent=result.intent)
