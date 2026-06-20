# Lola

Lola is a local-first voice agent prototype for computer use on macOS.

## Project Overview

Lola lets a user control desktop apps with voice. It listens for spoken
commands, transcribes them locally, asks a bounded planner what action to take,
and then uses local macOS UI automation to open apps, inspect screens, click
controls, type text, and continue from the observed result.

The problem it tackles is the gap between voice assistants and real computer
use. Most assistants can answer questions or trigger a fixed shortcut, but they
do not reliably operate arbitrary desktop apps. Lola prototypes a safer
computer-use loop:

```text
hear command -> understand intent -> choose a safe tool -> act -> observe -> continue
```

The current MVP is:

```text
microphone or console transcript
-> bounded LLM planner
-> Peekaboo/macOS tool executor
-> observe/act loop with confirmation for sends
```

The active demo path uses Parakeet for English ASR, Silero VAD for microphone
segmentation, OpenAI for planning, and Peekaboo for local UI observation and
actions. Ollama, Sherpa, LiveKit, AppleScript, Moonshine, and faster-whisper
experiments remain documented or parked in code, but they are not the primary
shipping path.

## Idea And Tech Stack

Core idea:

- Keep audio capture and desktop execution local.
- Use an LLM for intent and step-by-step planning.
- Keep tools bounded so the model cannot run arbitrary shell commands.
- Observe the UI after actions instead of blindly chaining clicks and typing.
- Ask for confirmation before sending drafted messages.

Technology stack:

- Python 3.12 and `uv` for the CLI/runtime.
- `sounddevice` for local microphone capture.
- Silero VAD for speech segmentation.
- NVIDIA NeMo Parakeet for local English ASR.
- OpenAI or Ollama for structured intent planning.
- Peekaboo for macOS screen/UI observation and UI actions.
- AppleScript/macOS automation for legacy/simple local actions.
- `unittest` for regression coverage.

## Product Demo

Demo link: `TODO: add video, hosted demo, or presentation link`

Suggested demo flow:

```text
1. Run Lola in console mode and ask it to open an app.
2. Ask it to search Gmail or Finder.
3. Ask it to draft a message in Slack/WhatsApp.
4. Show the native confirmation before sending.
5. Run the same flow from microphone input.
```

## Status

This is hackathon-grade software. It can open apps, observe UI state, click
visible elements, type text, press hotkeys, and continue planning from the
latest result. It is intentionally bounded: the model can only choose tools
from `lola/tool_registry.py`; it cannot run arbitrary shell commands.

What works best today:

- Console commands with OpenAI planning and Peekaboo execution.
- Microphone commands with Parakeet + Silero VAD in moderate noise.
- Simple multi-step app tasks where the accessibility tree exposes useful
  labels or input fields.
- Message drafting with a native macOS confirmation before Enter is pressed.

Known limits:

- Parakeet is batch ASR in this repo, not streaming partial ASR.
- Silero VAD detects speech, not the speaker. Loud nearby speech can still
  trigger the agent.
- Peekaboo depends on macOS Accessibility and Screen Recording permissions.
- Some apps expose poor accessibility labels, so the planner may need a future
  screenshot/OCR fallback.
- The OpenAI planner sends the transcript and compressed UI context to OpenAI.
  Add a privacy/redaction layer before using it on sensitive screens.

## Setup

Use Python 3.12 and `uv`.

```bash
uv sync
```

Grant permissions to the terminal app that runs Lola:

- Microphone
- Accessibility
- Screen Recording

For OpenAI planning:

```bash
export OPENAI_API_KEY=...
```

For local Ollama planning, start Ollama and pull a model:

```bash
ollama serve
ollama pull qwen2.5:14b
```

## Quick Start

Console mode is the fastest way to validate the agent loop before involving
microphone/ASR:

```bash
uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --debug-intent
```

Example commands:

```text
open Brave Browser
open Gmail in Brave and search for emails from Rahul
send Hi to Pranjal on Slack
open Finder and search for passport
```

Microphone mode:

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

The CLI prints `listening....` when it is ready, `heard: ...` when ASR emits a
final transcript, and `ok:` or `error:` after tool execution.

## Microphone Setup

List devices:

```bash
uv run lola --list-devices
```

Probe levels:

```bash
uv run lola --mic-probe 5 --debug-audio --device 0
```

macOS built-in microphones commonly capture at 48 kHz. Lola opens the device at
its native/default capture rate by default, then resamples internally to 16 kHz
for VAD and ASR. With `--debug-audio`, you should see both the capture rate and
the processing rate.

Silero VAD is the recommended noisy-room mode:

```bash
--vad-mode silero
--silero-start-probability 0.50
--silero-stop-probability 0.35
```

If background speech triggers too often, raise `--silero-start-probability` to
`0.60` or `0.70`. If your own commands are missed, lower it to `0.40`.

Adaptive RMS VAD remains available:

```bash
uv run lola --input mic \
  --asr-provider parakeet \
  --vad-mode adaptive \
  --start-threshold 0.035 \
  --stop-threshold 0.020 \
  --noise-multiplier 8 \
  --start-confirm-ms 120 \
  --debug-audio \
  --device 0
```

## ASR Providers

Active command-surface providers:

| Provider | Flag | Notes |
| --- | --- | --- |
| Parakeet | `--asr-provider parakeet` | Default mic ASR. Uses Lola microphone capture, VAD, utterance buffering, then NVIDIA NeMo Parakeet batch transcription. |
| Sherpa | `--asr-provider sherpa` | Streaming experiment. Requires local Sherpa ONNX model files. |

Default Parakeet model:

```text
nvidia/parakeet-tdt_ctc-110m
```

The larger `nvidia/parakeet-tdt-0.6b-v2` can be more accurate but is slower and
larger. The NeMo stack requires the tokenizers pin in `requirements.txt` /
`pyproject.toml`.

Moonshine and faster-whisper are intentionally disabled from `--asr-provider`
in this build. Their old implementation code is still present in `lola/asr.py`
for reference and possible rollback.

## Intent Providers

| Provider | Flag | Use |
| --- | --- | --- |
| OpenAI | `--intent-provider openai` | Best current planner quality. Requires `OPENAI_API_KEY`. |
| Ollama | `--intent-provider ollama` | Local planning. Slower and less reliable with current local models. |

Both providers must return Lola's bounded `tool_plan` schema. Invalid JSON,
unknown tools, or unsafe plans are rejected as `unknown command` or an execution
error. Rule-based tool calling is disabled.

OpenAI options:

```bash
--openai-model gpt-4.1-mini
--openai-timeout 30
--openai-api-key-env OPENAI_API_KEY
--debug-intent
```

Ollama options:

```bash
--ollama-model qwen2.5:14b
--ollama-host http://localhost:11434
--ollama-timeout 30
--debug-intent
```

Add `--intent-require-wake` if commands must start with a Lola wake phrase.

## Tool Execution

Backends:

| Backend | Flag | Notes |
| --- | --- | --- |
| Dry run | `--tools dry-run` | Prints planned tools without side effects. |
| Peekaboo | `--tools peekaboo` | Active UI automation path. Observes screen, clicks elements, types text, and presses hotkeys. |
| AppleScript | `--tools applescript` | Legacy macOS executor for simple app and text actions. |

Current safe tools:

- `open_app(app)`
- `open_brave_browser()`
- `open_tab(url, browser?)`
- `open_gmail()`
- `open_obsidian_note(text?)`
- `dictate_append(text)`
- `type_text(text)`
- `observe_screen(app?)`
- `click_ui(target?, element_id?, snapshot?, app?)`
- `press_hotkey(keys, app?)`
- `click(target)` legacy alias

The runtime executes one visual action at a time, observes after clicks, and
feeds the result back into the planner. This avoids blindly clicking or typing
through stale UI state.

For send-message tasks, Lola drafts the text first and asks for native macOS
confirmation before pressing Enter. Use `--no-confirm-send` only when you want
to disable that safety check.

## Useful Commands

See [COMMANDS.md](COMMANDS.md) for copy/paste commands.

More detailed notes:

- [docs/current-status.md](docs/current-status.md)
- [docs/agent-runtime.md](docs/agent-runtime.md)
- [docs/how_asr_works.md](docs/how_asr_works.md)
- [docs/tool-call-options.md](docs/tool-call-options.md)

## Tests

Run the suite:

```bash
uv run python -m unittest discover -v
```

Run focused tests:

```bash
uv run python -m unittest tests.test_agent_runtime tests.test_asr -v
```

## Repository Notes

- `scratch/` contains local smoke scripts and is ignored.
- `.env`, `.venv`, local model downloads, Python caches, and IDE metadata are
  ignored.
- No license file is included yet. Choose one before public release.
