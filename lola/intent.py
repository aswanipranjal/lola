"""Rule-based intent parsing for the first local MVP."""

from __future__ import annotations

import re
import string

from .events import Intent, SpeechSegment


DEFAULT_WAKE_WORDS = (
    "lola",
    "hey lola",
    "ok lola",
    "लोला",
)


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
        stripped = text.strip()
        for wake_word in sorted(self._wake_words, key=len, reverse=True):
            pattern = _wake_pattern(wake_word)
            match = pattern.match(stripped)
            if match is None:
                continue
            command = stripped[match.end() :].lstrip(string.punctuation + string.whitespace)
            if not command:
                return ""
            return command
        return None


def _normalize(text: str) -> str:
    return " ".join(text.casefold().strip().split())


def _clean_slot(text: str) -> str:
    return text.strip().strip(string.punctuation + string.whitespace)


def _wake_pattern(wake_word: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in wake_word.split()]
    separator = r"[\s,.:;!?-]+"
    return re.compile(rf"^{separator.join(parts)}(?=$|[\s,.:;!?-])", re.IGNORECASE)


def _title_app(app: str) -> str:
    known = {
        "chrome": "Google Chrome",
        "google chrome": "Google Chrome",
        "safari": "Safari",
        "terminal": "Terminal",
        "slack": "Slack",
        "notes": "Notes",
    }
    normalized = _normalize(app)
    return known.get(normalized, app.strip())
