"""Intent parsing for the local voice-agent MVP."""

from __future__ import annotations

import json
import re
import string
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .events import Intent, SpeechSegment


DEFAULT_WAKE_WORDS = (
    "lola",
    "hey lola",
    "ok lola",
    "लोला",
)

DEFAULT_OLLAMA_TOOLS = (
    "open_app",
    "open_brave_browser",
    "open_tab",
    "open_gmail",
    "click",
    "type_text",
)


class IntentParserBackend(Protocol):
    def parse(self, segment: SpeechSegment) -> Intent | None:
        """Parse a speech segment into an intent."""


@dataclass(frozen=True)
class OllamaIntentConfig:
    model: str = "llama3.2:3b"
    host: str = "http://localhost:11434"
    timeout_seconds: float = 8.0
    tools: tuple[str, ...] = DEFAULT_OLLAMA_TOOLS
    temperature: float = 0.0
    require_wake_word: bool = False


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
        fallback: IntentParserBackend | None = None,
        log=None,
    ) -> None:
        self._config = config or OllamaIntentConfig()
        self._wake_words = tuple(word.casefold() for word in wake_words)
        self._fallback = fallback or IntentParser(wake_words)
        self._log = log

    def parse(self, segment: SpeechSegment) -> Intent | None:
        if not segment.final:
            return None

        command = _strip_wake_word(segment.text, self._wake_words)
        has_wake_word = command is not None
        if command is None:
            if self._config.require_wake_word:
                return None
            command = segment.text.strip()
        if not _normalize(command):
            return Intent(name="noop", raw_text=segment.text)

        try:
            plan = self._request_plan(command)
            return self._intent_from_plan(plan, raw_text=segment.text)
        except (OllamaIntentError, OSError, TimeoutError, ValueError) as exc:
            self._log_debug(f"ollama intent fallback: {exc}")
            fallback_intent = self._fallback.parse(segment)
            if fallback_intent is not None:
                return fallback_intent
            if has_wake_word or self._config.require_wake_word:
                return None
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
                {"role": "system", "content": _ollama_system_prompt(self._config.tools)},
                {"role": "user", "content": command},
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
                "steps": normalized["steps"],
                "needs_confirmation": normalized["needs_confirmation"],
                "clarifying_question": normalized["clarifying_question"],
            },
            raw_text=raw_text,
        )

    def _log_debug(self, message: str) -> None:
        if self._log is not None:
            self._log(message)


class OllamaIntentError(RuntimeError):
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
    tool_list = ", ".join(tools)
    return (
        "You are Lola's local intent recognition engine. Convert the user's "
        "voice command into a small tool plan. Return only JSON matching the "
        "provided schema. Use only these tool names: "
        f"{tool_list}. Prefer a short deterministic plan. For Gmail in Brave, "
        "use open_brave_browser then open_gmail. If the command is ambiguous, "
        "set needs_confirmation or clarifying_question instead of inventing "
        "details. Do not include tools outside the allowlist."
    )


def _ollama_plan_schema(tools: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "should_act": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "intent": {"type": "string"},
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
            "steps",
            "needs_confirmation",
            "clarifying_question",
        ],
    }


def _validate_ollama_plan(plan: dict[str, Any], tools: tuple[str, ...]) -> dict[str, Any]:
    should_act = plan.get("should_act")
    confidence = plan.get("confidence")
    intent = plan.get("intent")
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
        "steps": normalized_steps,
        "needs_confirmation": needs_confirmation,
        "clarifying_question": clarifying_question,
    }
