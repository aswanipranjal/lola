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
ConfirmFn = Callable[[str], bool]


APP_AFFORDANCES: dict[str, dict[str, Any]] = {
    "finder": {
        "app": "Finder",
        "capabilities": {
            "search_shortcut": "cmd+f",
            "search_shortcut_use": (
                "Focus Finder's search field. Useful for file-search requests "
                "when no search field is currently focused."
            ),
        },
    },
    "spotify": {
        "app": "Spotify",
        "capabilities": {
            "search_shortcut": "cmd+k",
            "search_shortcut_use": (
                "Open Spotify search/command palette. Useful when the UI tree "
                "does not expose a search field."
            ),
        },
    },
}


@dataclass(frozen=True)
class ExecutionRecord:
    transcript: str
    intent: str
    steps: tuple[dict[str, Any], ...]
    ok: bool
    message: str
    task_frame: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentContext:
    max_items: int = 8
    transcripts: list[str] = field(default_factory=list)
    results: list[ExecutionRecord] = field(default_factory=list)
    active_task_frame: dict[str, Any] = field(default_factory=dict)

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
                    "task_frame": result.task_frame,
                }
                for result in self.results
            ],
            "active_task_frame": dict(self.active_task_frame),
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
        confirm_send: ConfirmFn | None = None,
    ) -> None:
        self._planner = planner
        self._tools = tools
        self._context = context or AgentContext()
        self._max_steps = max(1, max_steps)
        self._log = log
        self._confirm_send = confirm_send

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
        task_frame = _intent_task_frame(intent)
        if task_frame:
            self._context.active_task_frame = task_frame
        result = self._execute_intent(intent)
        self._context.add_result(
            ExecutionRecord(
                transcript=intent.raw_text,
                intent=intent.name,
                steps=_intent_steps(intent),
                ok=result.ok,
                message=result.message,
                task_frame=task_frame,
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
                if not self._confirm_forced_step(forced_step):
                    return _summarize_loop_result(
                        ToolResult(
                            ok=True,
                            message="send cancelled; draft left typed",
                            intent=last_result.intent if last_result is not None else None,
                        ),
                        executed,
                    )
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
                    active_task_frame=self._context.active_task_frame,
                )
                if step_count < self._max_steps or _can_force_after_budget(intent):
                    forced_step = _forced_step_after(
                        intent,
                        result=result,
                        active_task_frame=self._context.active_task_frame,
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
            click_guarded = _guard_click_ui_step(executable_intent, context=self._context)
            if click_guarded.feedback is not None:
                self._record_guard_feedback(executable_intent, click_guarded.feedback)
                last_result = click_guarded.feedback
                step_count += 1
                continue
            executable_intent = click_guarded.intent
            guarded = _guard_type_text_step(
                executable_intent,
                context=self._context,
                active_request=segment.text,
            )
            if guarded.blocked is not None:
                return _summarize_loop_result(guarded.blocked, executed)
            if guarded.feedback is not None:
                self._record_guard_feedback(executable_intent, guarded.feedback)
                last_result = guarded.feedback
                step_count += 1
                continue
            executable_intent = guarded.intent
            if self._intent_requires_confirmation(executable_intent):
                return _summarize_loop_result(
                    ToolResult(
                        ok=True,
                        message="send cancelled; draft left typed",
                        intent=last_result.intent if last_result is not None else executable_intent,
                    ),
                    executed,
                )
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
                active_task_frame=self._context.active_task_frame,
            )
            if step_count < self._max_steps or _can_force_after_budget(executable_intent):
                forced_step = _forced_step_after(
                    executable_intent,
                    result=result,
                    active_task_frame=self._context.active_task_frame,
                    send_message_typed=send_message_typed,
                )

        if last_result is None:
            return ToolResult(ok=False, message="unknown command")
        return _summarize_loop_result(last_result, executed)

    def _confirm_forced_step(self, step: dict[str, Any]) -> bool:
        if step.get("requires_confirmation") != "send_message":
            return True
        prompt = step.get("confirmation_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            prompt = "Send the drafted message?"
        if self._confirm_send is None:
            return False
        return self._confirm_send(prompt)

    def _intent_requires_confirmation(self, intent: Intent) -> bool:
        if not _is_enter_hotkey_intent(intent):
            return False
        if not _previous_step_typed_task_message(self._context):
            return False
        if self._confirm_send is None:
            return True
        return not self._confirm_send("Send the drafted message?")

    def _execute_intent(self, intent: Intent) -> ToolResult:
        if intent.name == "unknown":
            return ToolResult(ok=False, message="unknown command", intent=intent)
        if intent.name == "tool_plan" and intent.slots.get("needs_confirmation"):
            return ToolResult(ok=False, message="unknown command", intent=intent)
        return self._tools.execute(intent)

    def _record_guard_feedback(self, intent: Intent, result: ToolResult) -> None:
        task_frame = _intent_task_frame(intent)
        if task_frame:
            self._context.active_task_frame = task_frame
        self._context.add_result(
            ExecutionRecord(
                transcript=intent.raw_text,
                intent=intent.name,
                steps=_intent_steps(intent),
                ok=result.ok,
                message=result.message,
                task_frame=task_frame or dict(self._context.active_task_frame),
            )
        )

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
                affordances = _app_affordances_for(
                    active_request,
                    active_task_frame=self._context.active_task_frame,
                    context=snapshot,
                )
                if affordances:
                    snapshot["app_affordances"] = affordances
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
                        "the latest observation supports it. If app_affordances are "
                        "present, treat them as optional app capabilities you may choose, "
                        "not as a mandatory script."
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
    planned_intent = step.get("intent")
    if not isinstance(planned_intent, str) or not planned_intent.strip():
        planned_intent = reason
    return Intent(
        name="tool_plan",
        slots={
            "intent": planned_intent,
            "confidence": 1.0,
            "steps": [{"tool": tool, "args": args}],
            "needs_confirmation": False,
            "clarifying_question": None,
        },
        raw_text=raw_text,
    )


def _with_task_frame(intent: Intent, task_frame: dict[str, Any]) -> Intent:
    slots = dict(intent.slots)
    slots["task_frame"] = dict(task_frame)
    return Intent(name=intent.name, slots=slots, raw_text=intent.raw_text)


@dataclass(frozen=True)
class _GuardedIntent:
    intent: Intent
    blocked: ToolResult | None = None
    feedback: ToolResult | None = None


def _guard_click_ui_step(intent: Intent, *, context: AgentContext) -> _GuardedIntent:
    if intent.name != "tool_plan":
        return _GuardedIntent(intent)
    steps = _intent_steps(intent)
    if len(steps) != 1 or steps[0].get("tool") not in {"click", "click_ui"}:
        return _GuardedIntent(intent)

    step = steps[0]
    args = step.get("args")
    if not isinstance(args, dict):
        return _GuardedIntent(intent)
    element_id = args.get("element_id") or args.get("id")
    if not isinstance(element_id, str) or not element_id.strip():
        return _GuardedIntent(intent)

    observation = _latest_observation(context)
    if not observation:
        return _GuardedIntent(intent)
    element = _observed_element_by_id(observation, element_id.strip())
    if not _is_non_actionable_observed_element(element):
        state_feedback = _click_state_evidence_feedback(
            element,
            context=context,
            intent=intent,
            element_id=element_id.strip(),
        )
        if state_feedback is not None:
            return _GuardedIntent(intent, feedback=state_feedback)
        return _GuardedIntent(intent)

    label = str(element.get("label") or element_id).strip()
    message = (
        "click_ui blocked: latest observation marks "
        f"{element_id.strip()} ({label}) as a non-actionable root/window "
        "container. Choose a visible control, input candidate, hotkey, or "
        "observe again instead."
    )
    return _GuardedIntent(
        intent,
        feedback=ToolResult(ok=False, message=message, intent=intent),
    )


def _guard_type_text_step(
    intent: Intent,
    *,
    context: AgentContext,
    active_request: str,
) -> _GuardedIntent:
    if intent.name != "tool_plan":
        return _GuardedIntent(intent)
    steps = _intent_steps(intent)
    if len(steps) != 1 or steps[0].get("tool") != "type_text":
        return _GuardedIntent(intent)

    step = steps[0]
    args = step.get("args")
    if not isinstance(args, dict):
        return _GuardedIntent(intent)

    task_frame = _intent_task_frame(intent) or context.active_task_frame
    if _type_text_is_ready(
        step,
        context=context,
        active_request=active_request,
        task_frame=task_frame,
    ):
        return _GuardedIntent(intent)

    latest_observation = _latest_observation_for_task(context, task_frame)
    if latest_observation:
        if _is_search_task_frame(task_frame):
            return _GuardedIntent(
                intent,
                feedback=ToolResult(
                    ok=False,
                    message=(
                        "type_text blocked: latest observation does not show a focused "
                        "or visible search input. Choose a visible search field, a "
                        "search/quick-switcher hotkey, a direct search URL, or observe "
                        "again before typing the search query."
                    ),
                    intent=intent,
                ),
            )
        return _GuardedIntent(
            intent,
            blocked=ToolResult(
                ok=False,
                message="type_text blocked: latest observation does not show a ready text input",
                intent=intent,
            ),
        )

    observe_args: dict[str, Any] = {}
    app = args.get("app") or task_frame.get("app")
    if isinstance(app, str) and app.strip():
        observe_args["app"] = app.strip()
    observe_intent = _single_step_intent(
        {"tool": "observe_screen", "args": observe_args},
        raw_text=intent.raw_text,
        reason="readiness_observation_before_type",
    )
    if observe_intent is not None and task_frame:
        observe_intent = _with_task_frame(observe_intent, task_frame)
    return _GuardedIntent(observe_intent or intent)


def _forced_step_after(
    intent: Intent,
    *,
    result: ToolResult,
    active_task_frame: dict[str, Any],
    send_message_typed: bool,
) -> dict[str, Any] | None:
    observation = _forced_observation_after(intent)
    if observation is not None:
        return observation
    send_after_text = _forced_send_after_text(intent, active_task_frame=active_task_frame)
    if send_after_text is not None:
        return send_after_text
    return _forced_submit_after_search_text(intent, active_task_frame=active_task_frame)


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


def _forced_send_after_text(intent: Intent, *, active_task_frame: dict[str, Any]) -> dict[str, Any] | None:
    if not _types_requested_send_message(intent, active_task_frame=active_task_frame):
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
    return {
        "tool": "press_hotkey",
        "args": hotkey_args,
        "requires_confirmation": "send_message",
        "confirmation_prompt": "Send the drafted message?",
    }


def _forced_submit_after_search_text(
    intent: Intent,
    *,
    active_task_frame: dict[str, Any],
) -> dict[str, Any] | None:
    if intent.name != "tool_plan":
        return None
    task_frame = _intent_task_frame(intent) or active_task_frame
    if not _is_search_task_frame(task_frame):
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
    app = args.get("app") or task_frame.get("app")
    if isinstance(app, str) and app.strip():
        hotkey_args["app"] = app.strip()
    return {"tool": "press_hotkey", "args": hotkey_args}


def _parse_observation_result(message: str) -> dict[str, Any]:
    try:
        parsed = json.loads(message)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _app_affordances_for(
    active_request: str,
    *,
    active_task_frame: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    apps = _context_app_names(active_request, active_task_frame, context)
    affordances: dict[str, Any] = {}
    for app in apps:
        normalized = _normalize_app_name(app)
        if normalized in APP_AFFORDANCES:
            entry = APP_AFFORDANCES[normalized]
            app_name = entry.get("app")
            if isinstance(app_name, str):
                affordances[app_name] = {
                    key: value
                    for key, value in entry.items()
                    if key != "app"
                }
    return affordances


def _context_app_names(
    active_request: str,
    active_task_frame: dict[str, Any],
    context: dict[str, Any],
) -> set[str]:
    apps: set[str] = set()
    app = active_task_frame.get("app")
    if isinstance(app, str) and app.strip():
        apps.add(app)

    for observation in _context_observations(context):
        observed_app = observation.get("app")
        if isinstance(observed_app, str) and observed_app.strip():
            apps.add(observed_app)

    folded_request = active_request.casefold()
    for normalized, affordance in APP_AFFORDANCES.items():
        app_name = affordance.get("app")
        if not isinstance(app_name, str):
            continue
        if normalized in folded_request or app_name.casefold() in folded_request:
            apps.add(app_name)
    return apps


def _context_observations(context: dict[str, Any]) -> list[dict[str, Any]]:
    results = context.get("recent_tool_results")
    if not isinstance(results, list):
        return []
    observations: list[dict[str, Any]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        message = result.get("message")
        if not isinstance(message, str):
            continue
        observation = _parse_observation_result(message)
        if observation.get("type") == "peekaboo_observation":
            observations.append(observation)
    return observations


def _normalize_app_name(app: str) -> str:
    return " ".join(app.casefold().split())


def _latest_observation(context: AgentContext) -> dict[str, Any]:
    for record in reversed(context.results):
        observation = _parse_observation_result(record.message)
        if observation.get("type") == "peekaboo_observation":
            return observation
    return {}


def _latest_observation_for_task(context: AgentContext, task_frame: dict[str, Any]) -> dict[str, Any]:
    observation = _latest_observation(context)
    if not observation:
        return {}
    app = task_frame.get("app")
    observed_app = observation.get("app")
    if isinstance(app, str) and app.strip() and isinstance(observed_app, str) and observed_app.strip():
        if not _apps_match_for_observation(app, observed_app):
            return {}
    return observation


def _apps_match_for_observation(task_app: str, observed_app: str) -> bool:
    normalized_task = _normalize_app_name(task_app)
    normalized_observed = _normalize_app_name(observed_app)
    if normalized_task == normalized_observed:
        return True
    browser_apps = {"brave", "brave browser", "google chrome", "chrome", "safari"}
    browser_hosted_apps = {"gmail", "google mail", "mail"}
    return normalized_task in browser_hosted_apps and normalized_observed in browser_apps


def _type_text_is_ready(
    step: dict[str, Any],
    *,
    context: AgentContext,
    active_request: str,
    task_frame: dict[str, Any],
) -> bool:
    observation = _latest_observation_for_task(context, task_frame)
    if not observation:
        if _previous_step_opens_text_entry(context):
            return True
        return _looks_like_direct_dictation(active_request)

    if _is_send_message_task_frame(task_frame) and _type_step_matches_task_message(step, task_frame):
        return _send_message_text_is_ready(step, task_frame=task_frame, observation=observation)

    if _is_search_task_frame(task_frame):
        return _search_text_is_ready(context=context, observation=observation)

    if _recent_step_opens_text_entry(context):
        return True

    input_candidates = observation.get("input_candidates")
    if isinstance(input_candidates, list) and input_candidates:
        return True

    if _active_conversation_matches_task_frame(step, task_frame, observation):
        return True

    for key in ("relevant_elements", "elements"):
        elements = observation.get(key)
        if not isinstance(elements, list):
            continue
        if any(_looks_like_text_input_element(element) for element in elements):
            return True

    return False


def _previous_step_opens_text_entry(context: AgentContext) -> bool:
    return _previous_step_is_hotkey(
        context,
        {"cmd+k", "command+k", "cmd+f", "command+f", "cmd+l", "command+l"},
    )


def _recent_step_opens_text_entry(context: AgentContext) -> bool:
    allowed = {"cmd+k", "command+k", "cmd+f", "command+f", "cmd+l", "command+l"}
    for record in reversed(context.results[-3:]):
        steps = record.steps
        if len(steps) != 1:
            return False
        step = steps[0]
        tool = step.get("tool")
        if tool == "observe_screen":
            continue
        if tool == "press_hotkey":
            args = step.get("args")
            if not isinstance(args, dict):
                return False
            keys = args.get("keys")
            if not isinstance(keys, str):
                return False
            normalized = keys.lower().replace(" ", "")
            return normalized in allowed
        return False
    return False


def _previous_step_is_hotkey(context: AgentContext, allowed_keys: set[str]) -> bool:
    if not context.results:
        return False
    steps = context.results[-1].steps
    if len(steps) != 1:
        return False
    step = steps[0]
    if step.get("tool") != "press_hotkey":
        return False
    args = step.get("args")
    if not isinstance(args, dict):
        return False
    keys = args.get("keys")
    if not isinstance(keys, str):
        return False
    normalized = keys.lower().replace(" ", "")
    return normalized in allowed_keys


def _looks_like_text_input_element(element: Any) -> bool:
    if not isinstance(element, dict):
        return False
    role = str(element.get("role") or "").casefold()
    label = str(element.get("label") or "").casefold()
    haystack = f"{role} {label}"
    return any(
        term in haystack
        for term in (
            "textfield",
            "text field",
            "textbox",
            "edit text",
            "search",
            "compose",
            "message",
            "input",
        )
    )


def _search_text_is_ready(
    *,
    context: AgentContext,
    observation: dict[str, Any],
) -> bool:
    if _recent_step_opens_text_entry(context):
        return True

    for key in ("input_candidates", "relevant_elements", "elements"):
        elements = observation.get(key)
        if not isinstance(elements, list):
            continue
        if any(_looks_like_search_input_element(element) for element in elements):
            return True
    return False


def _looks_like_search_input_element(element: Any) -> bool:
    if not isinstance(element, dict):
        return False
    role = str(element.get("role") or "").casefold()
    label = str(element.get("label") or "").casefold()
    haystack = f"{role} {label}"
    if any(term in haystack for term in ("address", "location", "url", "mail.google.com")):
        return False
    if role in {"searchfield", "search field"}:
        return True
    return "search" in haystack


def _send_message_text_is_ready(
    step: dict[str, Any],
    *,
    task_frame: dict[str, Any],
    observation: dict[str, Any],
) -> bool:
    input_candidates = observation.get("input_candidates")
    if isinstance(input_candidates, list) and _has_message_composer(input_candidates):
        return True

    for key in ("relevant_elements", "elements"):
        elements = observation.get(key)
        if isinstance(elements, list) and _has_message_composer(elements):
            return True

    return _active_conversation_matches_task_frame(step, task_frame, observation)


def _has_message_composer(elements: list[Any]) -> bool:
    return any(_looks_like_message_composer_element(element) for element in elements)


def _looks_like_message_composer_element(element: Any) -> bool:
    if not isinstance(element, dict):
        return False
    role = str(element.get("role") or "").casefold()
    label = str(element.get("label") or "").casefold()
    haystack = f"{role} {label}"
    if "search" in haystack:
        return False
    if any(term in haystack for term in ("message", "compose", "reply", "write")):
        return True
    return role in {"textarea"}


def _looks_like_direct_dictation(text: str) -> bool:
    return bool(re.search(r"^\s*(?:type|write|paste|dictate)\b", text, re.IGNORECASE))


def _observed_element_by_id(observation: dict[str, Any], element_id: str) -> dict[str, Any]:
    for key in ("relevant_elements", "elements", "input_candidates"):
        elements = observation.get(key)
        if not isinstance(elements, list):
            continue
        for element in elements:
            if isinstance(element, dict) and element.get("id") == element_id:
                return element
    return {}


def _is_non_actionable_observed_element(element: dict[str, Any]) -> bool:
    if not element:
        return False
    if element.get("clickable") is False:
        return True
    return element.get("ui_kind") == "root_container"


def _click_state_evidence_feedback(
    element: dict[str, Any],
    *,
    context: AgentContext,
    intent: Intent,
    element_id: str,
) -> ToolResult | None:
    if _looks_like_actionable_control(element):
        return None
    task_frame = _intent_task_frame(intent) or context.active_task_frame
    target_tokens = _task_target_tokens(task_frame)
    if not target_tokens:
        return None
    label = str(element.get("label") or "")
    label_tokens = _meaningful_tokens(label)
    if label_tokens != target_tokens:
        return None
    if not _previous_click_selected_task_target(context, target_tokens):
        return None
    target_text = " ".join(sorted(target_tokens))
    message = (
        "click_ui blocked: latest observation marks "
        f"{element_id} ({label.strip() or target_text}) as state evidence for "
        "the already selected task target, not the next actionable control. "
        "Choose an input candidate, type the pending text, use a hotkey, or "
        "observe again instead."
    )
    return ToolResult(ok=False, message=message, intent=intent)


def _looks_like_actionable_control(element: dict[str, Any]) -> bool:
    role = str(element.get("role") or "").casefold()
    label = str(element.get("label") or "").casefold()
    haystack = f"{role} {label}"
    if any(
        term in haystack
        for term in (
            "textfield",
            "text field",
            "textbox",
            "search",
            "compose",
            "message",
            "input",
            "send",
            "play",
        )
    ):
        return True
    return role in {"checkbox", "menu", "menuitem", "menu item"}


def _task_target_tokens(task_frame: dict[str, Any]) -> set[str]:
    for key in ("recipient", "target", "song", "media_title", "query", "title"):
        value = task_frame.get(key)
        if isinstance(value, str) and value.strip():
            return _meaningful_tokens(value)
    return set()


def _previous_click_selected_task_target(context: AgentContext, target_tokens: set[str]) -> bool:
    for record in reversed(context.results):
        steps = record.steps
        if len(steps) != 1:
            continue
        step = steps[0]
        if step.get("tool") not in {"click", "click_ui"}:
            continue
        result = _parse_observation_result(record.message)
        if result.get("type") == "peekaboo_action":
            clicked = result.get("clicked_element")
            if isinstance(clicked, str) and target_tokens.issubset(_meaningful_tokens(clicked)):
                return True
        args = step.get("args")
        if isinstance(args, dict):
            target = args.get("target")
            if isinstance(target, str) and target_tokens.issubset(_meaningful_tokens(target)):
                return True
        return False
    return False


def _active_conversation_matches_task_frame(
    step: dict[str, Any],
    task_frame: dict[str, Any],
    observation: dict[str, Any],
) -> bool:
    if not _is_send_message_task_frame(task_frame):
        return False
    if not _type_step_matches_task_message(step, task_frame):
        return False

    recipient = task_frame.get("recipient")
    if not isinstance(recipient, str) or not recipient.strip():
        return False
    recipient_tokens = _meaningful_tokens(recipient)
    if not recipient_tokens:
        return False
    if _observation_looks_like_profile_or_details(observation):
        return False

    for key in ("relevant_elements", "elements"):
        elements = observation.get(key)
        if not isinstance(elements, list):
            continue
        for element in elements:
            if not isinstance(element, dict):
                continue
            if element.get("ui_kind") != "root_container":
                continue
            label_tokens = _meaningful_tokens(str(element.get("label") or ""))
            if recipient_tokens.issubset(label_tokens):
                return True
    return False


def _observation_looks_like_profile_or_details(observation: dict[str, Any]) -> bool:
    labels: list[str] = []
    for key in ("relevant_elements", "elements"):
        elements = observation.get(key)
        if not isinstance(elements, list):
            continue
        for element in elements:
            if isinstance(element, dict):
                label = element.get("label")
                if isinstance(label, str):
                    labels.append(label.casefold())
    haystack = " ".join(labels)
    return any(
        phrase in haystack
        for phrase in (
            "profile",
            "contact info",
            "contact details",
            "user info",
            "about",
            "block contact",
            "report contact",
        )
    )


def _type_step_matches_task_message(step: dict[str, Any], task_frame: dict[str, Any]) -> bool:
    args = step.get("args")
    if not isinstance(args, dict):
        return False
    typed_text = args.get("text")
    message_text = task_frame.get("message")
    if not isinstance(typed_text, str) or not isinstance(message_text, str):
        return False
    return typed_text.strip().casefold() == message_text.strip().casefold()


def _meaningful_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.casefold())
        if len(token) >= 2
    }


def _types_requested_send_message(intent: Intent, *, active_task_frame: dict[str, Any]) -> bool:
    if intent.name != "tool_plan":
        return False
    task_frame = _intent_task_frame(intent) or active_task_frame
    if not _is_send_message_task_frame(task_frame):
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
    if not isinstance(typed_text, str) or not typed_text.strip():
        return False
    message_text = task_frame.get("message")
    if not isinstance(message_text, str) or not message_text.strip():
        return False
    return typed_text.strip().casefold() == message_text.casefold()


def _intent_task_frame(intent: Intent) -> dict[str, Any]:
    value = intent.slots.get("task_frame")
    return dict(value) if isinstance(value, dict) else {}


def _is_send_message_task_frame(task_frame: dict[str, Any]) -> bool:
    task_type = task_frame.get("type") or task_frame.get("intent")
    if not isinstance(task_type, str):
        return False
    return task_type.casefold() == "send_message"


def _is_search_task_frame(task_frame: dict[str, Any]) -> bool:
    task_type = task_frame.get("type") or task_frame.get("intent")
    return isinstance(task_type, str) and "search" in task_type.casefold()


def _is_enter_hotkey_intent(intent: Intent) -> bool:
    if intent.name != "tool_plan":
        return False
    steps = _intent_steps(intent)
    if len(steps) != 1:
        return False
    step = steps[0]
    if step.get("tool") != "press_hotkey":
        return False
    args = step.get("args")
    if not isinstance(args, dict):
        return False
    keys = args.get("keys")
    return isinstance(keys, str) and keys.strip().casefold() in {"enter", "return"}


def _previous_step_typed_task_message(context: AgentContext) -> bool:
    if not _is_send_message_task_frame(context.active_task_frame):
        return False
    message = context.active_task_frame.get("message")
    if not isinstance(message, str) or not message.strip():
        return False
    if not context.results:
        return False
    steps = context.results[-1].steps
    if len(steps) != 1:
        return False
    step = steps[0]
    if step.get("tool") != "type_text":
        return False
    args = step.get("args")
    if not isinstance(args, dict):
        return False
    typed_text = args.get("text")
    return isinstance(typed_text, str) and typed_text.strip().casefold() == message.strip().casefold()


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
