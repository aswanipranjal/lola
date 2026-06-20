# Lola Current Status

This is a handoff note for continuing after context compaction.

## Last Committed Baseline

```text
a724087 Add bounded agent runtime and Peekaboo tools
```

## Uncommitted Work After Baseline

- Observation compression and relevance ranking for Peekaboo observations.
- Compact Peekaboo action-result summaries before they enter planner context.
- Safe pending-step continuation after planner failures.
- Native microphone capture-rate support with internal resampling to ASR rate.
- Docs and tests for the above.

Do not blindly commit `scratch/`; it contains local smoke scripts.

## What Works

- ASR/provider scaffold exists:
  - faster-whisper batch through `MicrophoneASR`
  - Moonshine streaming
  - Parakeet batch
  - Sherpa scaffold
- Ollama planner is the default intent provider.
- Rule-based tool calling is disabled.
- Tool registry is bounded.
- Peekaboo executor can open apps, observe screens, click UI elements, paste/type text, and press hotkeys.
- Brave "open and click new tab" worked in earlier validation.
- WhatsApp observation is rich enough to find the Pallavi chat entry.
- Observation compression turns noisy WhatsApp labels into ranked `relevant_elements`.
- Mac mic native sample-rate issue is addressed for `MicrophoneASR`:
  - open selected device at native/default capture rate, often 48 kHz
  - resample blocks to 16 kHz before VAD/ASR
- Full test suite last passed with:

```text
72 tests passed
```

## What Has Not Worked

- Spotify observation was poor. Peekaboo mostly saw generic `group`, window buttons, and menus, not useful Spotify controls.
- WhatsApp opened Pallavi chat/profile but did not reliably send `Hi`.
- Local models sometimes return invalid JSON after screen/action context.
- Safe pending continuation is too trusting:
  - It can continue `type_text` after a click without verifying that a text field/composer is focused.
  - This is a generic risk, not a WhatsApp-specific issue.
- Local models struggle when the context is long or noisy.

## Key Insight

Do not solve this with WhatsApp-specific recipes.

The generic failure pattern is:

```text
model chooses plausible UI element
-> click succeeds
-> app state may not be ready for next action
-> runtime continues or replans without verifying progress
```

The fix should be a generic action-verification loop:

```text
observe -> plan one action -> execute -> observe -> verify progress -> next action
```

## Current Architecture

```text
ASR transcript
-> AgentRuntime
-> OllamaIntentParser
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

1. Tighten pending-step continuation.
   Do not allow `click_ui -> type_text` without a post-click observation/verifier.

2. Add generic action verification.
   After visual actions, run:

   ```text
   click_ui -> observe_screen -> verify progress -> next action
   ```

3. Add typed-action readiness checks.
   Before `type_text`, require evidence of a focused/visible text input, composer, search field, or an explicit verifier decision from the latest observation.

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
README.md
docs/agent-runtime.md
docs/how_asr_works.md
lola/agent_runtime.py
lola/asr.py
lola/cli.py
lola/intent.py
lola/tool_registry.py
lola/tools.py
tests/test_agent_runtime.py
tests/test_asr.py
tests/test_cli.py
tests/test_tools.py
```
