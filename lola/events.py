"""Shared event types for the voice-agent pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AudioUtterance:
    samples: tuple[float, ...]
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass(frozen=True)
class SpeechSegment:
    text: str
    language: str | None = None
    confidence: float | None = None
    final: bool = True


@dataclass(frozen=True)
class Intent:
    name: str
    slots: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    message: str
    intent: Intent | None = None
