"""Intent parsing for the local voice-agent MVP."""

from __future__ import annotations

import json
import os
import base64
import re
import string
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from .events import Intent, SpeechSegment
from .tool_registry import DEFAULT_TOOL_REGISTRY


DEFAULT_WAKE_WORDS = (
    "lola",
    "hey lola",
    "ok lola",
    "लोला",
)

DEFAULT_OLLAMA_TOOLS = DEFAULT_TOOL_REGISTRY.names


class IntentParserBackend(Protocol):
    def parse(self, segment: SpeechSegment) -> Intent | None:
        """Parse a speech segment into an intent."""


@dataclass(frozen=True)
class OllamaIntentConfig:
    model: str = "llama3.2:3b"
    host: str = "http://localhost:11434"
    timeout_seconds: float = 30.0
    tools: tuple[str, ...] = DEFAULT_OLLAMA_TOOLS
    temperature: float = 0.0
    require_wake_word: bool = False


@dataclass(frozen=True)
class OpenAIIntentConfig:
    model: str = "gpt-4.1-mini"
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: float = 30.0
    tools: tuple[str, ...] = DEFAULT_OLLAMA_TOOLS
    temperature: float | None = None
    require_wake_word: bool = False
    api_key_env: str = "OPENAI_API_KEY"


class IntentParser:
    def __init__(self, wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS) -> None:
        self._wake_words = tuple(word.casefold() for word in wake_words)

    def parse(self, segment: SpeechSegment) -> Intent | None:
        if not segment.final:
            return None

        command = self._strip_wake_word(segment.text)
        if command is None:
            return None

        normalized = _normalize(command)
        if not normalized:
            return Intent(name="noop", raw_text=segment.text)

        open_match = re.match(r"^(open|launch|start)\s+(.+)$", normalized)
        if open_match:
            return Intent(
                name="open_app",
                slots={"app": _title_app(_clean_slot(open_match.group(2)))},
                raw_text=segment.text,
            )

        click_match = re.match(r"^(click|press|tap)\s+(.+)$", normalized)
        if click_match:
            return Intent(
                name="click",
                slots={"target": _clean_slot(click_match.group(2))},
                raw_text=segment.text,
            )

        type_match = re.match(r"^(type|write)\s+(.+)$", normalized)
        if type_match:
            return Intent(
                name="type_text",
                slots={"text": type_match.group(2).strip()},
                raw_text=segment.text,
            )

        return Intent(name="unknown", slots={"text": command}, raw_text=segment.text)

    def _strip_wake_word(self, text: str) -> str | None:
        return _strip_wake_word(text, self._wake_words)


class OllamaIntentParser:
    """Intent parser backed by a local Ollama chat model.

    The model produces a validated plan only. Execution remains owned by Lola's
    tool layer so a model cannot invoke arbitrary local actions directly.
    """

    def __init__(
        self,
        config: OllamaIntentConfig | None = None,
        wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS,
        log=None,
    ) -> None:
        self._config = config or OllamaIntentConfig()
        self._wake_words = tuple(word.casefold() for word in wake_words)
        self._log = log
        self._context: Mapping[str, Any] = {}

    def parse(self, segment: SpeechSegment) -> Intent | None:
        if not segment.final:
            return None

        command = _strip_wake_word(segment.text, self._wake_words)
        if command is None:
            if self._config.require_wake_word:
                return None
            command = segment.text.strip()
        if not _normalize(command):
            return Intent(name="noop", raw_text=segment.text)

        try:
            plan = self._request_plan(command)
            self._log_debug(f"ollama plan: {plan}")
            return self._intent_from_plan(plan, raw_text=segment.text)
        except (OllamaIntentError, OSError, TimeoutError, ValueError) as exc:
            self._log_debug(f"ollama intent unknown: {exc}")
            return Intent(
                name="unknown",
                slots={
                    "text": command,
                    "reason": "ollama_intent_unavailable",
                    "error": str(exc),
                },
                raw_text=segment.text,
            )

    def _request_plan(self, command: str) -> dict[str, Any]:
        body = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": _openai_system_prompt(self._config.tools)},
                {"role": "user", "content": self._build_user_prompt(command)},
            ],
            "stream": False,
            "format": _ollama_plan_schema(self._config.tools),
            "options": {"temperature": self._config.temperature},
        }
        request = urllib.request.Request(
            f"{self._config.host.rstrip('/')}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._config.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaIntentError(f"ollama request failed: {exc}") from exc

        content = payload.get("message", {}).get("content")
        if not isinstance(content, str):
            raise OllamaIntentError("ollama response did not include message.content")
        try:
            plan = json.loads(content)
        except json.JSONDecodeError as exc:
            raise OllamaIntentError(f"ollama returned invalid JSON: {exc}") from exc
        if not isinstance(plan, dict):
            raise OllamaIntentError("ollama plan was not a JSON object")
        return plan

    def _intent_from_plan(self, plan: dict[str, Any], raw_text: str) -> Intent:
        normalized = _validate_ollama_plan(plan, self._config.tools)
        if not normalized["should_act"]:
            return Intent(name="unknown", slots={"text": raw_text}, raw_text=raw_text)
        if not normalized["steps"]:
            return Intent(name="noop", raw_text=raw_text)

        return Intent(
            name="tool_plan",
            slots={
                "intent": normalized["intent"],
                "confidence": normalized["confidence"],
                "task_frame": normalized["task_frame"],
                "steps": normalized["steps"],
                "needs_confirmation": normalized["needs_confirmation"],
                "clarifying_question": normalized["clarifying_question"],
            },
            raw_text=raw_text,
        )

    def _log_debug(self, message: str) -> None:
        if self._log is not None:
            self._log(message)

    def set_context(self, context: Mapping[str, Any]) -> None:
        self._context = context

    def _build_user_prompt(self, command: str) -> str:
        return json.dumps(
            {
                "current_context": self._context,
                "user_transcript": command,
            },
            ensure_ascii=True,
        )


class OllamaIntentError(RuntimeError):
    pass


class OpenAIIntentParser:
    """Intent parser backed by OpenAI Chat Completions.

    The cloud model only returns a Lola tool plan. Local validation, the safe
    tool registry, and the executor still own all side effects.
    """

    def __init__(
        self,
        config: OpenAIIntentConfig | None = None,
        wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS,
        log=None,
    ) -> None:
        self._config = config or OpenAIIntentConfig()
        self._wake_words = tuple(word.casefold() for word in wake_words)
        self._log = log
        self._context: Mapping[str, Any] = {}

    def parse(self, segment: SpeechSegment) -> Intent | None:
        if not segment.final:
            return None

        command = _strip_wake_word(segment.text, self._wake_words)
        if command is None:
            if self._config.require_wake_word:
                return None
            command = segment.text.strip()
        if not _normalize(command):
            return Intent(name="noop", raw_text=segment.text)

        try:
            plan = self._request_plan(command)
            self._log_debug(f"openai plan: {plan}")
            return self._intent_from_plan(plan, raw_text=segment.text)
        except (OpenAIIntentError, OllamaIntentError, OSError, TimeoutError, ValueError) as exc:
            self._log_debug(f"openai intent unknown: {exc}")
            return Intent(
                name="unknown",
                slots={
                    "text": command,
                    "reason": "openai_intent_unavailable",
                    "error": str(exc),
                },
                raw_text=segment.text,
            )

    def _request_plan(self, command: str) -> dict[str, Any]:
        api_key = os.environ.get(self._config.api_key_env)
        if not api_key:
            raise OpenAIIntentError(f"{self._config.api_key_env} is not set")

        body: dict[str, Any] = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": _openai_system_prompt(self._config.tools)},
                {"role": "user", "content": self._build_user_content(command)},
            ],
            "response_format": {"type": "json_object"},
            "store": False,
        }
        if self._config.temperature is not None:
            body["temperature"] = self._config.temperature

        request = urllib.request.Request(
            f"{self._config.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._config.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace").strip()
            raise OpenAIIntentError(f"openai request failed: {exc.code} {detail}") from exc
        except urllib.error.URLError as exc:
            raise OpenAIIntentError(f"openai request failed: {exc}") from exc

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise OpenAIIntentError("openai response did not include choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise OpenAIIntentError("openai choice was not an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise OpenAIIntentError("openai choice did not include message")
        content = message.get("content")
        if not isinstance(content, str):
            raise OpenAIIntentError("openai response did not include message.content")
        try:
            plan = json.loads(content)
        except json.JSONDecodeError as exc:
            raise OpenAIIntentError(f"openai returned invalid JSON: {exc}") from exc
        if not isinstance(plan, dict):
            raise OpenAIIntentError("openai plan was not a JSON object")
        return plan

    def _intent_from_plan(self, plan: dict[str, Any], raw_text: str) -> Intent:
        plan = _coerce_tool_plan_shape(plan, self._config.tools)
        normalized = _validate_ollama_plan(plan, self._config.tools)
        if not normalized["should_act"]:
            return Intent(name="unknown", slots={"text": raw_text}, raw_text=raw_text)
        if not normalized["steps"]:
            return Intent(name="noop", raw_text=raw_text)

        return Intent(
            name="tool_plan",
            slots={
                "intent": normalized["intent"],
                "confidence": normalized["confidence"],
                "task_frame": normalized["task_frame"],
                "steps": normalized["steps"],
                "needs_confirmation": normalized["needs_confirmation"],
                "clarifying_question": normalized["clarifying_question"],
            },
            raw_text=raw_text,
        )

    def _log_debug(self, message: str) -> None:
        if self._log is not None:
            self._log(message)

    def set_context(self, context: Mapping[str, Any]) -> None:
        self._context = context

    def _build_user_prompt(self, command: str) -> str:
        return json.dumps(
            {
                "current_context": self._context,
                "user_transcript": command,
            },
            ensure_ascii=True,
        )

    def _build_user_content(self, command: str) -> str | list[dict[str, Any]]:
        prompt = self._build_user_prompt(command)
        data_url = _latest_context_screenshot_data_url(self._context)
        if data_url is None:
            return prompt
        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]


class OpenAIIntentError(RuntimeError):
    pass


def _normalize(text: str) -> str:
    return " ".join(text.casefold().strip().split())


def _clean_slot(text: str) -> str:
    return text.strip().strip(string.punctuation + string.whitespace)


def _wake_pattern(wake_word: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in wake_word.split()]
    separator = r"[\s,.:;!?-]+"
    return re.compile(rf"^{separator.join(parts)}(?=$|[\s,.:;!?-])", re.IGNORECASE)


def _strip_wake_word(text: str, wake_words: tuple[str, ...]) -> str | None:
    stripped = text.strip()
    for wake_word in sorted(wake_words, key=len, reverse=True):
        pattern = _wake_pattern(wake_word)
        match = pattern.match(stripped)
        if match is None:
            continue
        command = stripped[match.end() :].lstrip(string.punctuation + string.whitespace)
        if not command:
            return ""
        return command
    return None


def _title_app(app: str) -> str:
    known = {
        "brave": "Brave Browser",
        "brave browser": "Brave Browser",
        "chrome": "Google Chrome",
        "google chrome": "Google Chrome",
        "safari": "Safari",
        "terminal": "Terminal",
        "slack": "Slack",
        "notes": "Notes",
    }
    normalized = _normalize(app)
    return known.get(normalized, app.strip())


def _ollama_system_prompt(tools: tuple[str, ...]) -> str:
    tool_list = DEFAULT_TOOL_REGISTRY.prompt_block(tools)
    return (
        "You are Lola's local planner for a voice computer-use agent. Convert "
        "the current user transcript into a small tool plan using the current "
        "context only when it is relevant. Return only JSON matching the "
        "provided schema. You may use only these tools:\n"
        f"{tool_list}\n"
        "The active user_transcript is the only task to execute. Treat "
        "current_context as state evidence only: use it to understand what is "
        "already open, focused, observed, or completed, but never copy an old "
        "transcript, search query, recipient, message, or destination into the "
        "current plan unless it is explicitly present in active_request or "
        "user_transcript. "
        "Always create and preserve a task_frame for the active request. "
        "The task_frame is the canonical LLM-understood intent and should carry "
        "stable fields such as type, app, recipient, message, query, target, "
        "url, or media_title when relevant. For example, 'send hi to Pranjal "
        "on Slack' should use task_frame={\"type\":\"send_message\","
        "\"app\":\"Slack\",\"recipient\":\"Pranjal\",\"message\":\"hi\"}. "
        "When current_context.active_task_frame exists, use it as the source "
        "of truth for recipient, message, app, media title, and query instead "
        "of reparsing the raw transcript on later steps. "
        "Choose only tools needed for the user's explicit request. Do not add "
        "extra destination tools just because an app was opened recently. If "
        "the command is ambiguous or not actionable, set should_act=false or "
        "needs_confirmation=true instead of inventing details. When "
        "current_context.agent_loop is present, return only the next single "
        "tool step. If current_context.app_affordances lists capabilities for "
        "the active app, you may choose those shortcuts when the observation "
        "does not expose a useful visible control; they are optional "
        "capabilities, not required scripts. When prior tool feedback says an "
        "element is state evidence or an already selected task target, do not "
        "click that element again; use the evidence to choose the next missing "
        "action. For example, after selecting a chat/contact, a header with "
        "that contact's name usually means the conversation is active, so look "
        "for an input candidate, type the message, use a hotkey, or observe "
        "again instead of opening the profile/header. "
        "If the user message includes an image, it is the latest screen "
        "screenshot from observe_screen. Treat that screenshot as primary "
        "visual evidence and use Peekaboo labels as metadata that may be "
        "incomplete. For UI tasks, use observe_screen before clicking unknown "
        "targets, then prefer click_ui with an element_id and snapshot from the "
        "latest peekaboo_observation. If that observation has relevant_elements, "
        "prefer those before the broader elements list. If it has "
        "input_candidates, prefer those before typing. Never use click_ui on an "
        "element marked clickable=false or ui_kind=root_container; those are "
        "window/container evidence, not useful action targets. For send_message tasks, "
        "the task_frame.message is the exact text to send and "
        "task_frame.recipient is the person/chat to navigate to. Do not type "
        "the app name as part of the recipient. Do not type task_frame.message "
        "until the current observation shows an input candidate/composer for the "
        "target conversation. If the recipient conversation is not clearly open "
        "and no clickable recipient row is visible, use the app's search or "
        "quick-switcher shortcut, then type only task_frame.recipient. After "
        "type_text(task_frame.message) "
        "for a send_message request, choose press_hotkey(keys='enter') next unless "
        "there is a visible send button that is safer. Opening or focusing an app is not complete "
        "when the user also asked to click, play, search, type, select, or operate "
        "inside that app. In that case, if there is no recent peekaboo_observation, "
        "choose observe_screen next. For requests like playing a song in Spotify, "
        "continue after opening the app: observe the screen, find search or a useful "
        "shortcut, enter the requested song, then choose the visible play/result "
        "target. Set should_act=false only after recent tool results show the full "
        "active_request is complete. Do not include tools outside the allowlist."
    )


def _openai_system_prompt(tools: tuple[str, ...]) -> str:
    return (
        _ollama_system_prompt(tools)
        + "\nReturn exactly one JSON object with these top-level keys: "
        "should_act, confidence, intent, task_frame, steps, needs_confirmation, "
        "clarifying_question. Each steps item must be {\"tool\": string, "
        "\"args\": object}. Do not return {\"name\": ..., \"parameters\": ...}."
    )


def _ollama_plan_schema(tools: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "should_act": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "intent": {"type": "string"},
            "task_frame": {
                "type": ["object", "null"],
                "additionalProperties": True,
            },
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "tool": {"type": "string", "enum": list(tools)},
                        "args": {"type": "object"},
                    },
                    "required": ["tool", "args"],
                },
            },
            "needs_confirmation": {"type": "boolean"},
            "clarifying_question": {"type": ["string", "null"]},
        },
        "required": [
            "should_act",
            "confidence",
            "intent",
            "task_frame",
            "steps",
            "needs_confirmation",
            "clarifying_question",
        ],
    }


def _coerce_tool_plan_shape(plan: dict[str, Any], tools: tuple[str, ...]) -> dict[str, Any]:
    """Normalize common tool-call JSON into Lola's planner schema.

    Some cloud models return `{"name": "...", "parameters": {...}}` even when
    asked for a higher-level plan. Treat that as a single tool step if the tool
    is allowlisted; validation still runs afterwards.
    """

    if "should_act" in plan:
        return _coerce_full_plan_shape(plan)

    steps = plan.get("steps")
    if isinstance(steps, list):
        coerced = _coerce_steps_shape(plan)
        normalized_steps = coerced.get("steps")
        if isinstance(normalized_steps, list) and all(
            isinstance(step, dict)
            and isinstance(step.get("tool"), str)
            and step.get("tool") in set(tools)
            and isinstance(step.get("args"), dict)
            for step in normalized_steps
        ):
            return {
                "should_act": True,
                "confidence": _coerce_confidence(plan.get("confidence"), default=0.8),
                "intent": str(plan.get("intent") or "tool_plan"),
                "task_frame": _coerce_task_frame(plan.get("task_frame")),
                "steps": normalized_steps,
                "needs_confirmation": bool(plan.get("needs_confirmation", False)),
                "clarifying_question": plan.get("clarifying_question"),
            }

    tool = plan.get("name") or plan.get("tool")
    args = plan.get("parameters") if "parameters" in plan else plan.get("args")
    if not isinstance(tool, str) or tool not in set(tools):
        return plan
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return plan

    return {
        "should_act": True,
        "confidence": 0.8,
        "intent": tool,
        "task_frame": _coerce_task_frame(plan.get("task_frame")),
        "steps": [{"tool": tool, "args": args}],
        "needs_confirmation": False,
        "clarifying_question": None,
    }


def _coerce_steps_shape(plan: dict[str, Any]) -> dict[str, Any]:
    steps = plan.get("steps")
    if not isinstance(steps, list):
        return plan

    normalized_steps: list[Any] = []
    changed = False
    for step in steps:
        if not isinstance(step, dict):
            normalized_steps.append(step)
            continue
        if "args" in step:
            normalized_steps.append(step)
            continue
        args = step.get("parameters")
        if args is None:
            args = {}
        normalized_steps.append({**step, "args": args})
        changed = True

    if not changed:
        return plan
    return {**plan, "steps": normalized_steps}


def _coerce_full_plan_shape(plan: dict[str, Any]) -> dict[str, Any]:
    coerced = _coerce_steps_shape(plan)
    return {
        **coerced,
        "confidence": _coerce_confidence(coerced.get("confidence"), default=0.8),
        "intent": str(coerced.get("intent") or "tool_plan"),
        "task_frame": _coerce_task_frame(coerced.get("task_frame")),
        "needs_confirmation": bool(coerced.get("needs_confirmation", False)),
        "clarifying_question": coerced.get("clarifying_question"),
    }


def _coerce_confidence(value: Any, *, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return default
    return min(1.0, max(0.0, float(value)))


def _coerce_task_frame(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): item
        for key, item in value.items()
        if isinstance(key, str)
        and item is not None
        and isinstance(item, str | int | float | bool | list | dict)
    }


def _latest_context_screenshot_data_url(context: Mapping[str, Any]) -> str | None:
    path, mime_type = _latest_context_screenshot(context)
    if path is None:
        return None
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if not data:
        return None
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _latest_context_screenshot(context: Mapping[str, Any]) -> tuple[str | None, str]:
    results = context.get("recent_tool_results")
    if not isinstance(results, list):
        return None, "image/png"
    for result in reversed(results):
        if not isinstance(result, dict):
            continue
        message = result.get("message")
        if not isinstance(message, str):
            continue
        try:
            payload = json.loads(message)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or payload.get("type") != "peekaboo_observation":
            continue
        path = payload.get("screenshot_path")
        if not isinstance(path, str) or not path:
            continue
        mime_type = payload.get("screenshot_mime_type")
        if not isinstance(mime_type, str) or not mime_type:
            mime_type = "image/png"
        return path, mime_type
    return None, "image/png"


def _validate_ollama_plan(plan: dict[str, Any], tools: tuple[str, ...]) -> dict[str, Any]:
    should_act = plan.get("should_act")
    confidence = plan.get("confidence")
    intent = plan.get("intent")
    task_frame = plan.get("task_frame")
    steps = plan.get("steps")
    needs_confirmation = plan.get("needs_confirmation")
    clarifying_question = plan.get("clarifying_question")

    if not isinstance(should_act, bool):
        raise OllamaIntentError("plan.should_act must be a boolean")
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        raise OllamaIntentError("plan.confidence must be numeric")
    if not 0 <= float(confidence) <= 1:
        raise OllamaIntentError("plan.confidence must be between 0 and 1")
    if not isinstance(intent, str):
        raise OllamaIntentError("plan.intent must be a string")
    normalized_task_frame = _coerce_task_frame(task_frame)
    if not isinstance(steps, list):
        raise OllamaIntentError("plan.steps must be a list")
    if not isinstance(needs_confirmation, bool):
        raise OllamaIntentError("plan.needs_confirmation must be a boolean")
    if clarifying_question is not None and not isinstance(clarifying_question, str):
        raise OllamaIntentError("plan.clarifying_question must be a string or null")

    allowed = set(tools)
    normalized_steps: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            raise OllamaIntentError("each plan step must be an object")
        tool = step.get("tool")
        args = step.get("args")
        if tool not in allowed:
            raise OllamaIntentError(f"plan used disallowed tool: {tool}")
        if not isinstance(args, dict):
            raise OllamaIntentError("step.args must be an object")
        normalized_steps.append({"tool": tool, "args": args})

    return {
        "should_act": should_act,
        "confidence": float(confidence),
        "intent": intent,
        "task_frame": normalized_task_frame,
        "steps": normalized_steps,
        "needs_confirmation": needs_confirmation,
        "clarifying_question": clarifying_question,
    }
