"""Pipeline orchestration for always-on voice control."""

from __future__ import annotations

from collections.abc import Callable

from .agent_runtime import AgentRuntime, ConfirmFn
from .asr import ASRBackend
from .events import Intent, SpeechSegment, ToolResult
from .intent import IntentParserBackend
from .tools import ToolExecutor


LogFn = Callable[[str], None]
READY_MESSAGE = "listening...."


class VoiceAgent:
    def __init__(
        self,
        asr: ASRBackend,
        parser: IntentParserBackend,
        tools: ToolExecutor,
        agent_max_steps: int = 1,
        log: LogFn = print,
        confirm_send: ConfirmFn | None = None,
    ) -> None:
        self._asr = asr
        self._orchestrator = IntentToolOrchestrator(
            planner=parser,
            tools=tools,
            max_steps=agent_max_steps,
            log=log,
            confirm_send=confirm_send,
        )
        self._log = log

    def run(self) -> None:
        self._log(READY_MESSAGE)
        for segment in self._asr.listen():
            if segment.final and segment.text.strip():
                self._log(f"heard: {segment.text}")
            result = self.handle_segment(segment)
            if result is not None:
                status = "ok" if result.ok else "error"
                self._log(f"{status}: {result.message}")
            self._log(READY_MESSAGE)

    def handle_segment(self, segment: SpeechSegment) -> ToolResult | None:
        return self._orchestrator.handle_segment(segment)

    def handle_intent(self, intent: Intent) -> ToolResult:
        return self._orchestrator.handle_intent(intent)


class IntentToolOrchestrator:
    """Compatibility wrapper around the bounded agent runtime."""

    def __init__(
        self,
        *,
        parser: IntentParserBackend | None = None,
        planner: IntentParserBackend | None = None,
        tools: ToolExecutor,
        max_steps: int = 1,
        log: LogFn = print,
        confirm_send: ConfirmFn | None = None,
    ) -> None:
        active_planner = planner or parser
        if active_planner is None:
            raise ValueError("IntentToolOrchestrator requires a planner")
        self._runtime = AgentRuntime(
            planner=active_planner,
            tools=tools,
            max_steps=max_steps,
            log=log,
            confirm_send=confirm_send,
        )

    @property
    def runtime(self) -> AgentRuntime:
        return self._runtime

    def handle_text(self, text: str, *, language: str | None = None) -> ToolResult | None:
        return self._runtime.handle_text(text, language=language)

    def handle_segment(self, segment: SpeechSegment) -> ToolResult | None:
        return self._runtime.handle_segment(segment)

    def handle_intent(self, intent: Intent) -> ToolResult:
        return self._runtime.handle_intent(intent)
