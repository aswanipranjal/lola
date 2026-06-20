"""Pipeline orchestration for always-on voice control."""

from __future__ import annotations

from collections.abc import Callable

from .asr import ASRBackend
from .events import Intent, SpeechSegment, ToolResult
from .intent import IntentParserBackend
from .tools import ToolExecutor


LogFn = Callable[[str], None]


class VoiceAgent:
    def __init__(
        self,
        asr: ASRBackend,
        parser: IntentParserBackend,
        tools: ToolExecutor,
        log: LogFn = print,
    ) -> None:
        self._asr = asr
        self._orchestrator = IntentToolOrchestrator(parser=parser, tools=tools, log=log)
        self._log = log

    def run(self) -> None:
        self._log("listening; type 'quit' to stop.")
        for segment in self._asr.listen():
            result = self.handle_segment(segment)
            if result is not None:
                status = "ok" if result.ok else "error"
                self._log(f"{status}: {result.message}")

    def handle_segment(self, segment: SpeechSegment) -> ToolResult | None:
        return self._orchestrator.handle_segment(segment)

    def handle_intent(self, intent: Intent) -> ToolResult:
        return self._orchestrator.handle_intent(intent)


class IntentToolOrchestrator:
    """Shared transcript -> intent -> tool bridge for all runtimes."""

    def __init__(
        self,
        parser: IntentParserBackend,
        tools: ToolExecutor,
        log: LogFn = print,
    ) -> None:
        self._parser = parser
        self._tools = tools
        self._log = log

    def handle_text(self, text: str, *, language: str | None = None) -> ToolResult | None:
        return self.handle_segment(SpeechSegment(text=text, language=language, final=True))

    def handle_segment(self, segment: SpeechSegment) -> ToolResult | None:
        intent = self._parser.parse(segment)
        if intent is None:
            self._log(f"ignored: {segment.text}")
            return None
        return self.handle_intent(intent)

    def handle_intent(self, intent: Intent) -> ToolResult:
        if intent.name == "unknown":
            if intent.slots.get("reason") == "ollama_intent_unavailable":
                return ToolResult(
                    ok=False,
                    message=(
                        "intent unavailable: Ollama did not parse the command "
                        f"({intent.slots.get('error', 'unknown error')})"
                    ),
                    intent=intent,
                )
            return ToolResult(
                ok=False,
                message=f"unrecognized command: {intent.slots.get('text', intent.raw_text)}",
                intent=intent,
            )
        return self._tools.execute(intent)
