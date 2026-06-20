# Lola Current Status

This is a handoff note for continuing after context compaction.

## Last Committed Baseline

```text
7a39d83 Improve observation context and mic capture
```

## Uncommitted Work After Baseline

- AgentRuntime now forces a fresh `observe_screen` after successful
  `click`/`click_ui` actions before the planner can choose the next action.
- Peekaboo observations now include regex-style `task_hints` for send-message
  commands: requested recipient, message text, recipient candidates, active
  chat/context, and input candidates.
- `--intent-provider openai` now uses OpenAI Chat Completions as a cloud
  planner backend with the same bounded `tool_plan` schema.
- OpenAI parser normalizes common single-tool JSON like
  `{"name":"open_app","parameters":{"app":"Slack"}}` into Lola's `tool_plan`
  schema instead of crashing.
- Send-message flows now force `press_hotkey(keys="enter")` immediately after
  a successful `type_text` when there is step budget left.
- Slack observations now add a `navigation_hint` when the requested recipient
  is not visible, nudging the planner toward `cmd+k -> recipient -> enter`
  instead of clicking the root Slack window/container.
- Tests and docs for the click -> observe -> act loop.

Do not blindly commit `scratch/`; it contains local smoke scripts.

## What Works

- ASR/provider scaffold exists:
  - faster-whisper batch through `MicrophoneASR`
  - Moonshine streaming
  - Parakeet batch
  - Sherpa scaffold
- Ollama planner is the default intent provider.
- OpenAI planner is available with `--intent-provider openai` and
  `OPENAI_API_KEY`.
- Rule-based tool calling is disabled.
- Tool registry is bounded.
- Peekaboo executor can open apps, observe screens, click UI elements, paste/type text, and press hotkeys.
- Brave "open and click new tab" worked in earlier validation.
- WhatsApp observation is rich enough to find the Pallavi chat entry.
- Observation compression turns noisy WhatsApp labels into ranked `relevant_elements`.
- Observation compression now also adds `task_hints` for message workflows,
  which should help Slack/WhatsApp-style commands avoid repeated clicks on
  generic containers.
- The runtime no longer blindly continues pending `type_text` or hotkey steps
  after a click. A click must be followed by a fresh observation before the
  model can act again.
- Mac mic native sample-rate issue is addressed for `MicrophoneASR`:
  - open selected device at native/default capture rate, often 48 kHz
  - resample blocks to 16 kHz before VAD/ASR
- Full test suite last passed with:

```text
84 tests passed
```

## What Has Not Worked

- Spotify observation was poor. Peekaboo mostly saw generic `group`, window buttons, and menus, not useful Spotify controls.
- WhatsApp opened Pallavi chat/profile but did not reliably send `Hi`.
- Local models sometimes return invalid JSON after screen/action context.
- The runtime now observes after clicks, but it does not yet verify whether the
  next typed action is safe. That still needs a generic verifier/readiness
  check against the latest observation.
- Local models struggle when the context is long or noisy.
- OpenAI planner currently sends the raw transcript and compressed planner
  context directly. There is no PrivacyFilter/redaction layer yet.

## Key Insight

Do not solve this with WhatsApp-specific recipes.

The generic failure pattern is:

```text
model chooses plausible UI element
-> click succeeds
-> app state may not be ready for next action
-> runtime must observe the changed state before the next action
```

The implemented first step is:

```text
observe -> plan one action -> click -> observe -> plan next action
```

The remaining fix is a generic action-verification loop:

```text
observe -> plan one action -> execute -> observe -> verify progress -> next action
```

## Current Architecture

```text
ASR transcript
-> AgentRuntime
-> OllamaIntentParser or OpenAIIntentParser
-> bounded ToolRegistry
-> PeekabooToolExecutor
-> ToolResult back into context
```

## Useful Commands

Console planner/executor test:

```bash
uv run lola --input console \
  --tools peekaboo \
  --agent-max-steps 6 \
  --ollama-model qwen3.5:latest \
  --ollama-timeout 60 \
  --debug-intent
```

OpenAI planner/executor test:

```bash
OPENAI_API_KEY=... uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 6 \
  --debug-intent
```

Mic probe after sample-rate fix:

```bash
uv run lola --mic-probe 5 \
  --debug-audio \
  --device 2 \
  --capture-sample-rate auto
```

Faster-whisper mic path:

```bash
uv run lola --input mic \
  --asr-provider faster-whisper \
  --device 2 \
  --capture-sample-rate auto \
  --sample-rate 16000 \
  --debug-audio
```

## Recommended Next Steps

1. Add typed-action readiness checks.
   Before `type_text`, require evidence of a focused/visible text input,
   composer, search field, or an explicit verifier decision from the latest
   observation.

2. Add PrivacyFilter before cloud planner calls.
   Redact emails, phone numbers, URLs, long labels/messages, and optionally
   map contact names to local aliases before sending context to OpenAI.

3. Add generic action verification.
   After visual actions, run:

   ```text
   click_ui -> observe_screen -> verify progress -> next action
   ```

4. Keep observation compression.
   It helped and should stay.

5. Reduce context noise further.
   Keep planner context to:
   - active request
   - last action
   - success/failure
   - clicked element
   - latest relevant elements

6. Consider a separate verifier prompt.
   Planner decides next action. Verifier answers:

   ```json
   {"ready": true, "reason": "...", "required_next": "continue"}
   ```

   or:

   ```json
   {"ready": false, "reason": "...", "required_next": "observe_screen"}
   ```

7. Avoid app overfitting.
   The generic loop should work across apps with accessible UI:

   ```text
   observe -> act -> observe -> verify -> act
   ```

## Files With Relevant Uncommitted Changes

```text
docs/agent-runtime.md
docs/current-status.md
lola/agent_runtime.py
lola/intent.py
lola/tools.py
README.md
tests/test_cli.py
tests/test_agent_runtime.py
tests/test_intent.py
tests/test_tools.py
```
