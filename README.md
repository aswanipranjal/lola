# Lola

Local-first voice agent prototype for computer use.

The goal is an always-on multilingual voice pipeline that can listen locally,
detect commands, and invoke desktop tools through local automation such as
AppleScript or Talon.

## Current MVP

This repo now has a runnable end-to-end pipeline scaffold:

1. `ConsoleASR` reads phrases from stdin as a stand-in for live ASR.
2. `MicrophoneASR` captures microphone audio, runs energy VAD, and emits full
   utterances.
3. `FasterWhisperTranscriber` turns utterances into multilingual transcripts.
4. `MoonshineMicASR` can run streaming English ASR for lower latency.
5. `LiveKit` runtime support is available through `lola-livekit` for
   always-on room audio, transcript streaming, interruption hooks, and dry-run
   tool orchestration.
6. `OllamaIntentParser` is the default intent engine and can parse natural
   commands without a wake prefix; `IntentParser` remains available for strict
   wake-word commands.
7. `ToolExecutor` executes the parsed intent with either dry-run logging or
   macOS AppleScript.

Install dependencies:

```bash
uv sync
```

Run the dry-run loop:

```bash
python main.py
```

Try:

```text
lola open chrome
lola open safari
lola type hello from lola
background speech that should be ignored
quit
```

Run with macOS AppleScript:

```bash
python main.py --tools applescript
```

Run with microphone input and faster-whisper:

```bash
python main.py --input mic --model base --model-device cpu --compute-type int8
```

Run with microphone input and Moonshine streaming ASR:

```bash
uv run lola --input mic --asr-provider moonshine --moonshine-model small-streaming \
  --moonshine-language en --stream-segments --device 0
```

Use `--debug-audio` or `--stream-segments` to print Moonshine partial and final
streamed phrases. Add `--moonshine-word-timestamps` to also print word timings
when the model provides them. The first Moonshine run may download the selected
model into Moonshine's local cache; later runs use the cached local model.

Run with microphone input and Sherpa streaming ASR:

```bash
uv run lola --input mic --asr-provider sherpa --device 0 --stream-segments \
  --language en \
  --sherpa-tokens /path/to/tokens.txt \
  --sherpa-encoder /path/to/encoder.onnx \
  --sherpa-decoder /path/to/decoder.onnx \
  --sherpa-joiner /path/to/joiner.onnx
```

Sherpa uses local ONNX model files. Download a streaming transducer model from
Sherpa's pretrained model list, then pass the model's `tokens.txt`, `encoder`,
`decoder`, and `joiner` paths explicitly. Add `--sherpa-vad-model
/path/to/silero_vad.onnx` to test Sherpa's neural VAD gate; without it, Lola
uses Sherpa online endpoint detection and emits final phrases only when Sherpa
detects an endpoint.

Run with microphone input and NVIDIA NeMo Parakeet:

```bash
uv run lola --input mic --asr-provider parakeet \
  --parakeet-model nvidia/parakeet-tdt_ctc-110m \
  --parakeet-device cpu \
  --language en --debug-audio --device 0 \
  --vad-mode adaptive --noise-multiplier 6
```

Parakeet currently uses Lola's `MicrophoneASR` path: local mic capture,
adaptive/fixed RMS VAD, complete utterance buffering, then NeMo batch
transcription. `nvidia/parakeet-tdt_ctc-110m` is the smaller Parakeet model we
tested after `nvidia/parakeet-tdt-0.6b-v2` proved too large for quick local
iteration. The Parakeet dependency stack uses `nemo-toolkit[asr]`; keep
`tokenizers>=0.22.0,<=0.23.0` pinned because `transformers==4.57.x` rejects
`tokenizers==0.23.1`.

Run with local Ollama intent recognition:

```bash
uv run lola --input mic --asr-provider moonshine --intent-provider ollama \
  --ollama-model qwen2.5:14b --stream-segments --device 0
```

The Ollama parser calls the local Ollama HTTP API at `http://localhost:11434`
by default. It returns a validated `tool_plan` intent containing an allowlisted
sequence such as `open_brave_browser -> open_gmail`. Real tool execution for
plans can run through dry-run output or the macOS tool executor. By default,
Ollama intent parsing does not require the wake prefix, so final ASR text such
as `Can you open Brave browser?` can be parsed while we improve wake/audio
reliability. Add `--intent-require-wake` to restore strict wake gating. If
Ollama is unavailable or returns an invalid plan, Lola reports `unknown command`
and does not run a rule-based fallback.

Make sure Ollama is running before using the default intent provider:

```bash
ollama serve
ollama pull llama3.2:3b
```

On the current local machine, installed Ollama models observed include
`qwen2.5:14b`, `qwen3.5:latest`, and `glm-5.1:cloud`; pass one explicitly with
`--ollama-model` if `llama3.2:3b` is not installed.

Run with OpenAI intent recognition:

```bash
OPENAI_API_KEY=... uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 6 \
  --debug-intent
```

OpenAI intent recognition uses the same bounded `tool_plan` schema and the
same local tool executor as Ollama. For now, it sends the transcript and
current compressed planner context directly to OpenAI. Add a privacy/redaction
filter before using it with sensitive screens.

## LiveKit Runtime

The classic `lola` CLI still owns the local microphone ASR experiments. The
new `lola-livekit` entrypoint adds a LiveKit worker path for the runtime we
want longer term:

```text
local microphone -> local STT -> Ollama intent plan -> dry-run tools
```

Install/sync dependencies:

```bash
uv sync
```

Run the local-microphone LiveKit runtime:

```bash
uv run lola-livekit --ollama-model qwen2.5:14b
```

Run as a worker for a local LiveKit server:

```bash
livekit-server --dev
uv run lola-livekit --audio-source livekit-room --ollama-model qwen2.5:14b dev
```

Useful LiveKit flags:

```bash
--agent-name lola
--language en
--audio-source local-mic
--stt-provider local-faster-whisper
--model base
--model-device cpu
--compute-type int8
--livekit-stt-model deepgram/nova-3
--ollama-model qwen2.5:14b
--intent-require-wake
--debug-intent
```

The LiveKit runtime listens to the local microphone by default, runs local VAD
and faster-whisper, sends final text through the same
`OllamaIntentParser`, and runs validated plans through `DryRunToolExecutor`. If
new speech starts while a tool task is active, the runtime cancels the active
task; the current tools are stubs, but the interruption boundary is now in the
right place for real actions.

Use `--audio-source livekit-room` to attach the same runtime to a LiveKit room.
The optional `--stt-provider livekit-inference` path uses LiveKit Inference
(`deepgram/nova-3` by default). That path requires LiveKit API credentials and
is useful as a managed streaming STT comparison, but it is not the local-first
default. The next local step is a LiveKit STT adapter around Sherpa or Moonshine
so the runtime can use true local streaming ASR instead of local batch Whisper.

## ASR Providers

Lola currently has four microphone ASR paths:

| Provider | Command flag | VAD / segmentation | Best use |
| --- | --- | --- | --- |
| faster-whisper | `--asr-provider faster-whisper` | Lola's `MicrophoneASR` uses `fixed` or `adaptive` RMS VAD, then sends complete utterances to faster-whisper. faster-whisper can also run its internal Silero VAD filter inside transcription unless `--disable-model-vad` is set. | Multilingual Whisper baseline and batch accuracy checks. |
| Moonshine | `--asr-provider moonshine` | Moonshine's `MicTranscriber` owns streaming capture, VAD, and phrase segmentation. Lola receives partial/final transcript events and routes completed phrases through intent parsing. | Lower-latency English command experiments. |
| Sherpa | `--asr-provider sherpa` | Sherpa online transducer ASR receives live mic blocks, prints partial/final text with `--stream-segments`, and emits endpointed final phrases. Optional `--sherpa-vad-model` enables Sherpa Silero VAD gating before ASR. | English streaming command experiments in noisy rooms. |
| Parakeet | `--asr-provider parakeet` | Lola's `MicrophoneASR` uses `fixed` or `adaptive` RMS VAD, writes the utterance to a temporary 16 kHz mono WAV, then calls NeMo `ASRModel.transcribe()`. | English batch accuracy experiments with NVIDIA Parakeet models. |

Provider-specific implications:

- `--vad-mode`, `--start-threshold`, `--stop-threshold`, `--noise-multiplier`,
  and `--denoise` apply to the `MicrophoneASR` paths: faster-whisper and
  Parakeet.
- Moonshine ignores Lola's RMS VAD because it runs its own streaming
  segmentation internally.
- `--moonshine-update-interval` controls how often Moonshine emits transcript
  updates while speech is ongoing.
- Sherpa requires explicit local model files via `--sherpa-tokens`,
  `--sherpa-encoder`, `--sherpa-decoder`, and `--sherpa-joiner`.
- Parakeet is batch-only in Lola right now. It does not emit streaming partials;
  use Moonshine or Sherpa for streaming ASR experiments.
- On the current macOS environment, `sherpa-onnx==1.13.3` installed but import
  failed because its extension expected `libonnxruntime.1.24.4.dylib` while the
  environment had a different ONNX Runtime dylib. Fix the Sherpa runtime/wheel
  before running the real provider locally.
- Wake behavior is controlled by the Ollama intent provider. By default it can
  parse unprefixed final ASR text; `--intent-require-wake` requires commands
  like `hey lola open safari`.

If the mic appears silent, list input devices and run a short level probe:

```bash
uv run lola --list-devices
uv run lola --mic-probe 5 --debug-audio
```

If the probe shows input devices but the RMS never rises while speaking, check
macOS microphone permission for the terminal app running Lola. If RMS rises but
commands are not emitted, lower the VAD thresholds:

```bash
uv run lola --input mic --debug-audio --start-threshold 0.005 --stop-threshold 0.003
```

Some macOS input devices, including the built-in MacBook microphone, run
natively at 48 kHz. Lola's `MicrophoneASR` paths now open the selected device
at its native/default capture rate by default and resample internally to the
16 kHz audio expected by faster-whisper, Parakeet, and Sherpa. With
`--debug-audio`, Lola prints both rates:

```bash
uv run lola --input mic --asr-provider faster-whisper \
  --device 2 --capture-sample-rate auto --debug-audio
```

Use `--capture-sample-rate 48000` to force the capture rate explicitly. Keep
`--sample-rate 16000` unless the ASR provider requires something else.

For noisy rooms on the faster-whisper path, Lola defaults to adaptive VAD. It
estimates the idle noise floor and starts recording only when the current RMS
rises above a multiplier:

```bash
uv run lola --input mic --debug-audio --device 0 \
  --vad-mode adaptive --noise-multiplier 5 \
  --start-threshold 0.015 --stop-threshold 0.010
```

Increase `--noise-multiplier` to reject more distant speech. Decrease it if
your own quieter commands are missed. Use `--vad-mode fixed` to return to the
old static-threshold behavior. These flags do not affect Moonshine.

For heavy room noise on the faster-whisper path, add pre-ASR spectral cleanup:

```bash
uv run lola --input mic --debug-audio --device 0 \
  --vad-mode adaptive --noise-multiplier 6 \
  --denoise spectral --denoise-strength 1.0 --denoise-min-gain 0.15 \
  --model base --model-device cpu --compute-type int8
```

This is most useful for steady background noise. It will not reliably remove
other nearby human voices; for that, use a closer headset/directional mic and
add speaker verification before ASR.

The first run can download the selected model through faster-whisper. For quick
microphone/VAD testing without loading a model:

```bash
python main.py --input mic --mock-transcript "lola open safari"
```

AppleScript can activate apps and paste text. UI clicking still needs a target
resolver, which is where Talon, accessibility APIs, or screenshot-based
inspection should plug in next.

## Intent Provider

Lola currently exposes these intent recognition paths:

| Provider | Command flag | Behavior |
| --- | --- | --- |
| Ollama parser | `--intent-provider ollama` | Default. Sends the command text to a local Ollama model and asks for structured JSON matching Lola's tool-plan schema. If the model does not produce a valid plan, Lola prints `unknown command`. |
| OpenAI parser | `--intent-provider openai` | Sends the command text and current compressed planner context to OpenAI Chat Completions and asks for the same structured tool-plan JSON. Requires `OPENAI_API_KEY`. |

Useful Ollama flags:

```bash
--ollama-model llama3.2:3b
--ollama-host http://localhost:11434
--ollama-timeout 30
--intent-require-wake
--debug-intent
```

Useful OpenAI flags:

```bash
--openai-model gpt-4.1-mini
--openai-base-url https://api.openai.com/v1
--openai-timeout 30
--openai-api-key-env OPENAI_API_KEY
--intent-require-wake
--debug-intent
```

The current tool-plan allowlist is defined in `lola/tool_registry.py` and
includes `open_app`, `open_brave_browser`, `open_tab`, `open_gmail`,
`open_obsidian_note`, `dictate_append`, `type_text`, `observe_screen`,
`click_ui`, `press_hotkey`, and legacy `click`. The planner validates model
output before returning an intent, so hallucinated tools are rejected instead
of being executed.

For local 14B planner models such as `qwen2.5:14b`, keep the timeout around
30 seconds. Shorter values can make valid commands appear as `unknown command`
because the local model has not finished producing structured JSON.

## Proposed Architecture

The current scaffold is:

```text
ASR transcript
-> AgentRuntime
-> Ollama planner with recent context + safe tool registry
-> structured tool_plan
-> ToolExecutor
-> ToolResult recorded back into AgentContext
```

See `docs/agent-runtime.md` for the current runtime scaffold and next steps.

The durable shape should stay modular:

- Audio input: microphone capture, device selection, echo cancellation.
- VAD: local voice activity detection to avoid constant ASR work.
- ASR: multilingual local transcription backend.
- Wake/command gate: decides whether a segment is meant for the agent.
- Planner: maps transcript + context to bounded structured tool plans.
- Agent runtime: stores recent transcripts/results and coordinates execution.
- Tool executor: AppleScript, Talon, shell, browser, or app-specific APIs.
- Safety ledger: logs every recognized command and tool invocation locally.

## ASR Direction

Good local candidates:

- `faster-whisper`: Python-friendly, CTranslate2-based, has integrated Silero
  VAD support and language detection from Whisper.
- `moonshine-voice`: local streaming ASR optimized for live voice interfaces;
  currently most useful for English command latency experiments.
- `sherpa-onnx`: wired as the next streaming ASR candidate because it has local
  streaming ASR, neural VAD options, and speaker-related tooling in the same
  ecosystem.
- `whisper.cpp`: strong fit for local macOS deployment and quantized models.
- Native macOS Speech: good latency, but local/multilingual behavior and
  privacy guarantees need careful validation.

The current implementation supports `faster-whisper` as the batch ASR baseline,
`moonshine-voice` as the first streaming ASR backend, and `sherpa-onnx` as a
third streaming candidate focused on English command reliability in noisy rooms
before revisiting multilingual ASR.

## Next Milestones

1. Download a Sherpa streaming English transducer model and fix the local
   Sherpa/ONNX Runtime import issue on macOS.
2. Phase 1: run Sherpa endpointing-only streaming ASR and compare transcript
   latency/accuracy against Moonshine.
3. Phase 2: run the same command set with `--sherpa-vad-model` enabled and
   compare whether neural VAD reduces false starts in noisy-room tests.
4. Benchmark Sherpa vs Moonshine vs faster-whisper on the same English command
   set, including noisy-room samples.
5. Add one or two high-value runtime tools such as `search_web(query)` and
   `observe_context()`; keep the registry bounded.
6. Add confirmation handling for `needs_confirmation=true`.
7. Later: add speaker verification or target-speaker gating so nearby human
   speech is less likely to trigger commands.
