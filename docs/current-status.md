# Lola Current Status

This is the current handoff note for continuing work after context compaction.

## Goal

Build a voice-driven computer-use agent for macOS:

```text
always-on audio
-> local VAD/ASR
-> LLM planner
-> bounded local tool execution
-> observe result
-> continue or stop
```

The current hackathon path is good enough to demo with console or microphone
input, OpenAI planning, and Peekaboo-based UI actions.

## Active Demo Path

```text
MicrophoneASR
-> Silero VAD
-> Parakeet batch ASR
-> OpenAIIntentParser
-> AgentRuntime observe/act loop
-> PeekabooToolExecutor
```

Recommended command:

```bash
uv run lola --input mic \
  --asr-provider parakeet \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --vad-mode silero \
  --debug-audio \
  --debug-intent \
  --device 0
```

Console validation command:

```bash
uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --debug-intent
```

## What Is Implemented

- `lola` CLI with console and microphone input.
- Parakeet is the default microphone ASR provider.
- `--asr-provider` currently exposes only `parakeet` and `sherpa`.
- Moonshine and faster-whisper are parked in code and disabled from the CLI
  provider choices.
- Microphone capture opens selected macOS devices at native/default capture
  rate, then resamples to 16 kHz for VAD/ASR.
- Silero VAD is available via `--vad-mode silero`.
- Adaptive/fixed RMS VAD remain available.
- NeMo/Parakeet noisy stdout/stderr/logging is suppressed around load and
  transcription paths.
- CLI prints:
  - `listening....` when ready
  - `heard: ...` when final ASR text is available
  - `ok:` or `error:` after execution
- OpenAI and Ollama intent providers both target the same bounded tool-plan
  schema.
- Rule-based tool calling is disabled.
- `AgentRuntime` executes bounded planner steps with recent context.
- Multi-step mode executes one visual step at a time.
- After `click_ui` or visual actions, the runtime forces a fresh observation
  before the planner can act again.
- Planner output can carry a model-owned `task_frame`, for example:

  ```json
  {"type": "send_message", "app": "Slack", "recipient": "Pranjal", "message": "Hi"}
  ```

- Runtime carries the active task frame between planning iterations.
- `type_text` is guarded. It is allowed only when there is evidence of a ready
  input/composer/search field, a recent text-entry hotkey, or an explicit
  direct dictation request.
- Search tasks force Enter after a successful search text entry.
- Send-message tasks type the draft first, then ask for native macOS
  confirmation before pressing Enter.
- Stale observations from another app are ignored for new app-specific tasks.
- App affordances exist for search-entry hints:
  - Finder: `cmd+f`
  - Spotify: `cmd+k`
- These are capabilities, not full deterministic app flows. The planner still
  decides the next tool call.
- Peekaboo executor can open apps, observe screens, click UI elements, type
  text, and press hotkeys.
- Peekaboo observation compression returns ranked `relevant_elements`,
  fallback `elements`, and generic `input_candidates`.

## What Works

- Console mode with OpenAI planner is the most reliable path.
- Voice path works when Parakeet gets a clean enough utterance.
- Slack send-message flow reached draft/send confirmation in testing.
- Brave/Gmail open flows work.
- Gmail search now needs the planner to focus a real search field or use a
  text-entry shortcut before `type_text`; the runtime will not blindly type
  into the address bar.
- Finder search no longer fails immediately because of stale observations from
  another app; the runtime now observes Finder first and lets the planner pick
  the next step.
- The loop continues listening after each task.

## Known Limits

- Parakeet is batch ASR here. First model load is slow; later utterances are
  faster.
- Silero VAD detects speech but does not identify the speaker. It cannot
  reliably ignore loud nearby human speech.
- OpenAI planning is more reliable than local Ollama planning, but it sends the
  transcript and compressed UI context to OpenAI.
- There is no PrivacyFilter/redaction layer yet.
- Peekaboo may return poor UI labels for apps like Spotify. Without useful
  accessibility labels or OCR/screenshot reasoning, the planner can choose
  plausible but wrong controls.
- WhatsApp can still expose profile/contact surfaces that look actionable.
  The runtime reduces blind continuation, but it does not fully verify semantic
  progress yet.
- Local Ollama models often produce invalid JSON or weak plans under long UI
  context.
- LiveKit runtime exists but is parked. The main `lola` CLI is the active path.
- Sherpa is wired as an experiment but still needs local model files and local
  runtime validation.

## Architecture

```text
ASR transcript
-> VoiceAgent
-> AgentRuntime
-> OpenAIIntentParser or OllamaIntentParser
-> bounded ToolRegistry
-> ToolExecutor
-> ToolResult/observation back into AgentContext
```

Important files:

- `lola/cli.py`: CLI args and component wiring.
- `lola/asr.py`: microphone capture, VAD, Parakeet, Sherpa, parked ASR code.
- `lola/intent.py`: OpenAI/Ollama planner adapters and plan validation.
- `lola/agent_runtime.py`: observe/act loop, task frame, type/send/search
  guards.
- `lola/tools.py`: dry-run, AppleScript, and Peekaboo executors.
- `lola/tool_registry.py`: bounded tool surface exposed to planners.
- `lola/confirmation.py`: native macOS confirmation prompt.

## Privacy State

Current remote-planner data sent to OpenAI:

- Latest user transcript.
- Recent tool result summaries.
- Active `task_frame`.
- Compressed Peekaboo observation context, including visible labels and element
  metadata.
- No raw screenshot by default.

Before a real privacy-first release, add a local `PrivacyFilter` that redacts
emails, phone numbers, long message previews, URLs, and optionally maps contact
names to local aliases before remote planner calls.

## Tests

Run:

```bash
uv run python -m unittest discover -v
```

Focused runtime/ASR tests:

```bash
uv run python -m unittest tests.test_agent_runtime tests.test_asr -v
```

## Recommended Next Steps

1. Do no more app-specific recipes unless the tool itself is explicitly
   app-specific, such as `open_gmail`.
2. Add an LLM verifier after each observation:

   ```json
   {"progress": true, "ready_for": "type_text", "reason": "message composer is focused"}
   ```

   or:

   ```json
   {"progress": false, "reason": "profile panel opened instead of chat input"}
   ```

3. Add a privacy filter before sending remote planner context.
4. Add screenshot/OCR fallback only when Peekaboo accessibility context is
   insufficient, and keep screenshot context short-lived.
5. Improve noisy-room robustness with better microphone hardware or speaker
   verification. VAD alone is not target-speaker isolation.
6. Decide whether to keep LiveKit and Sherpa as shipped experiments or move
   them to a separate branch/module after the hackathon.
