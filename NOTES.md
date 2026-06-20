# Lola Notes

This file is intentionally short. The maintained handoff and design docs are:

- [README.md](README.md): shipping overview and setup.
- [COMMANDS.md](COMMANDS.md): copy/paste commands.
- [docs/current-status.md](docs/current-status.md): current implementation state,
  known limits, and next steps.
- [docs/agent-runtime.md](docs/agent-runtime.md): planner/runtime loop and
  guardrails.
- [docs/how_asr_works.md](docs/how_asr_works.md): microphone, VAD, sample rate,
  and ASR details.
- [docs/tool-call-options.md](docs/tool-call-options.md): tool registry,
  executor choices, and computer-use direction.

## Current Demo Path

```text
mic or console
-> Parakeet/Silero or typed transcript
-> OpenAI planner
-> AgentRuntime
-> Peekaboo tools
```

Use `COMMANDS.md` for runnable commands.
