"""Agent runtime loop for transcript -> plan -> tool execution."""

from __future__ import annotations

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
        pending_steps: list[dict[str, Any]] = []
        for step_index in range(self._max_steps):
            self._set_planner_context(
                active_request=segment.text,
                step_index=step_index + 1,
                max_steps=self._max_steps,
                pending_steps=pending_steps,
            )

            intent = self._planner.parse(segment)
            if intent is None:
                pending_result = self._execute_pending_step(pending_steps)
                if pending_result is not None:
                    result, tool_name = pending_result
                    executed.append(tool_name)
                    last_result = result
                    if not result.ok:
                        return _summarize_loop_result(result, executed)
                    continue
                if last_result is not None:
                    return _summarize_loop_result(last_result, executed)
                self._log(f"ignored: {segment.text}")
                return None

            if self._is_stop_intent(intent):
                pending_result = self._execute_pending_step(pending_steps)
                if pending_result is not None:
                    result, tool_name = pending_result
                    executed.append(tool_name)
                    last_result = result
                    if not result.ok:
                        return _summarize_loop_result(result, executed)
                    continue
                if last_result is not None:
                    return _summarize_loop_result(last_result, executed)
                return self.handle_intent(intent)

            executable_intent = _first_step_intent(intent) if self._max_steps > 1 else intent
            pending_steps = _safe_pending_steps_after(executable_intent, _remaining_steps(intent))
            result = self.handle_intent(executable_intent)
            executed.extend(_intent_tool_names(executable_intent))
            last_result = result
            if self._max_steps == 1:
                return result
            if not result.ok:
                return _summarize_loop_result(result, executed)

        if last_result is None:
            return ToolResult(ok=False, message="unknown command")
        return _summarize_loop_result(last_result, executed)

    def _execute_pending_step(
        self,
        pending_steps: list[dict[str, Any]],
    ) -> tuple[ToolResult, str] | None:
        if not pending_steps:
            return None
        step = pending_steps.pop(0)
        tool = step.get("tool")
        args = step.get("args")
        if not isinstance(tool, str) or not isinstance(args, dict):
            return None
        intent = Intent(
            name="tool_plan",
            slots={
                "intent": "pending_tool_step",
                "confidence": 1.0,
                "steps": [{"tool": tool, "args": args}],
                "needs_confirmation": False,
                "clarifying_question": None,
                "continued_from_prior_plan": True,
            },
        )
        return self.handle_intent(intent), tool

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
        pending_steps: list[dict[str, Any]] | None = None,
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
                    "pending_steps": list(pending_steps or []),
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
                        "If pending_steps are present, they came from a previously valid "
                        "plan and may be used as simple continuation actions after a click."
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


def _remaining_steps(intent: Intent) -> tuple[dict[str, Any], ...]:
    steps = _intent_steps(intent)
    if len(steps) <= 1:
        return ()
    return steps[1:]


def _safe_pending_steps_after(
    executable_intent: Intent,
    remaining_steps: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    if not remaining_steps:
        return []
    tool_names = _intent_tool_names(executable_intent)
    if not tool_names:
        return []
    first_tool = tool_names[0]
    if first_tool not in {"click", "click_ui", "type_text"}:
        return []

    safe_steps: list[dict[str, Any]] = []
    for step in remaining_steps:
        tool = step.get("tool")
        args = step.get("args")
        if tool not in {"type_text", "press_hotkey"} or not isinstance(args, dict):
            break
        safe_steps.append({"tool": tool, "args": args})
    return safe_steps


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
