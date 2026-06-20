# Lola Status Notes

## Compaction Handoff

Current objective: build a local-first voice agent that can reliably understand
English voice commands in a noisy environment, then route them through a local
intent engine and eventually desktop tools.

Current working shape:

```text
microphone -> VAD/segmentation -> ASR -> Ollama intent plan -> tool executor
```

New LiveKit runtime shape:

```text
local microphone -> local STT -> Ollama intent plan -> dry-run tools
```

Implemented so far:

- `faster-whisper` batch ASR provider with Lola-side RMS/adaptive VAD.
- Optional faster-whisper internal Silero VAD remains enabled unless
  `--disable-model-vad` is passed.
- `moonshine-voice` streaming ASR provider for lower-latency English command
  experiments.
- Moonshine partial/final segment logging via `--stream-segments`.
- Optional Moonshine word timing logging via `--moonshine-word-timestamps`.
- `sherpa-onnx` is now added as a third ASR provider behind
  `--asr-provider sherpa`.
- Sherpa Phase 1 is wired for streaming English transducer ASR with local model
  files and partial/final segment logging via `--stream-segments`.
- Sherpa Phase 2 has an optional Silero VAD gate via `--sherpa-vad-model`; this
  should be tested separately from Sherpa endpointing-only mode.
- Ollama intent parser with structured JSON output validation.
- Ollama is now the default intent provider and does not require a wake prefix
  unless `--intent-require-wake` is passed.
- Rule-based parser remains available via `--intent-provider rule`.
- `tool_plan` intents now print dry-run step plans such as
  `open_brave_browser() -> open_gmail()`.
- If Ollama is unavailable for an unprefixed command, Lola now reports an
  explicit intent-unavailable error instead of silently logging `ignored`.
- `lola-livekit` has been added as the v0.1 LiveKit runtime path. It listens to
  the local microphone by default, runs local VAD and faster-whisper, sends
  final text to the existing Ollama parser, and runs stub dry-run tool plans.
- The LiveKit runtime has an interruption boundary: new speech cancels any
  currently active tool task. Today the tools are stubs, but this is where real
  cancellable browser/tool work should attach.

Important current observations:

- Moonshine gave clearer streaming transcripts than faster-whisper batch in
  early local testing.
- faster-whisper `turbo` produced better text than `base`, but was still slow.
- The main unsolved problem is noisy-room audio reliability, especially nearby
  competing human speech.
- RMS/adaptive VAD can detect energy and rough speech boundaries, but it cannot
  identify the speaker.
- Spectral denoise helps steady noise, but it does not reliably remove other
  people speaking.
- Single-mic far-field separation of "my voice" from other human voices is
  fundamentally limited; speaker verification and/or better microphone capture
  will likely be needed.
- Local Ollama was reachable from the host environment on
  `http://localhost:11434`; installed models observed were `qwen2.5:14b`,
  `qwen3.5:latest`, and `glm-5.1:cloud`. Use one of those with
  `--ollama-model` unless `llama3.2:3b` is pulled.
- `sherpa-onnx==1.13.3` was added to dependencies, but importing it on the
  current macOS environment failed because the Sherpa extension expected
  `libonnxruntime.1.24.4.dylib` and the environment had a different ONNX
  Runtime dylib. Fix the Sherpa wheel/runtime combination before real mic
  testing.
- LiveKit does not currently use the local Sherpa/Moonshine ASR providers. The
  default LiveKit runtime STT is local faster-whisper over local mic audio, so
  it is local-first but still batch ASR after VAD. `--audio-source livekit-room`
  switches the same runtime to a LiveKit room. `--stt-provider
  livekit-inference` is available for managed streaming STT comparison and
  requires LiveKit API credentials.

Recommended next implementation:

1. Run `uv sync`, then test `uv run lola-livekit --ollama-model qwen2.5:14b
   console`.
2. Run a local LiveKit server with `livekit-server --dev`, then test
   `uv run lola-livekit --ollama-model qwen2.5:14b dev`.
3. Build a LiveKit STT adapter around Sherpa or Moonshine so LiveKit runtime
   audio can use true local streaming ASR instead of local batch Whisper.
4. Download/validate a Sherpa streaming English transducer model and point Lola
   at its `tokens.txt`, `encoder.onnx`, `decoder.onnx`, and `joiner.onnx`.
5. Run Phase 1: Sherpa endpointing-only streaming ASR.
6. Run Phase 2: Sherpa ASR with `--sherpa-vad-model /path/to/silero_vad.onnx`.
7. Benchmark Sherpa against Moonshine and faster-whisper using the same spoken
   command set and noisy-room captures.
8. After ASR/VAD is stable, wire real `tool_plan` execution for browser flows
   such as `open_brave_browser -> open_tab -> open_gmail`.

## Goal

Build a local-first, always-on voice agent for computer use. The current focus
is the speech pipeline:

```text
microphone -> VAD -> optional denoise -> ASR -> intent -> tool
```

## Current Pipeline

- Audio input uses `sounddevice`.
- `MicrophoneASR` reads 16 kHz mono blocks.
- Default block size is 30 ms.
- For faster-whisper, Lola VAD emits full utterances before ASR runs.
- Batch ASR provider is `faster-whisper`.
- Streaming ASR provider is `moonshine-voice` for English command latency
  experiments.
- For Moonshine, Moonshine's `MicTranscriber` owns streaming capture, VAD, and
  phrase segmentation.
- Intent recognition defaults to a local Ollama model that returns a validated
  tool plan. The deterministic wake-word rule parser is still available.
- Tool execution currently supports dry-run and AppleScript.
- `lola-livekit` adds a LiveKit worker runtime for room audio, interruption
  handling, and dry-run plan execution. Default STT is local faster-whisper;
  managed LiveKit Inference STT is optional.

The faster-whisper path is not streaming ASR. It waits for VAD to finish an
utterance, then transcribes the whole utterance. The Moonshine path uses
Moonshine's streaming microphone API and emits completed streamed phrases into
the same intent pipeline.

## Implemented Components

### ASR

- `ConsoleASR`: stdin-based development input.
- `MicrophoneASR`: microphone input with VAD and pluggable transcriber.
- `FasterWhisperTranscriber`: lazy-loads faster-whisper models and returns
  `SpeechSegment`.
- `MoonshineMicASR`: uses Moonshine's microphone streaming API and emits final
  `SpeechSegment`s when Moonshine completes a streamed phrase. It can also log
  partial streamed text updates.
- `FixedTranscriptTranscriber`: test/debug transcriber for mic/VAD plumbing.

### VAD

- `fixed` mode: static RMS thresholds.
- `adaptive` mode: tracks idle noise floor and derives start/stop thresholds.
- Adaptive VAD is the default.
- These modes apply to the faster-whisper path only.
- Moonshine uses its own built-in streaming VAD/phrase segmentation; Lola
  receives Moonshine transcript events rather than raw utterances.

Useful flags:

```bash
--vad-mode adaptive
--noise-multiplier 5
--noise-update-alpha 0.05
--start-threshold 0.015
--stop-threshold 0.010
--silence-ms 700
```

Moonshine's main streaming timing knob is:

```bash
--moonshine-update-interval 0.25
```

### Denoise

Added optional pre-ASR spectral denoise:

```bash
--denoise spectral
--denoise-strength 1.0
--denoise-min-gain 0.15
--noise-profile-ms 1000
```

This uses idle audio as a stationary-noise profile and applies conservative
spectral subtraction before ASR.

Important limitation: this helps with steady noise, but does not reliably remove
other people talking. Competing speech overlaps the same frequencies and has the
same structure as the target voice.

### Wake Parsing

Wake parsing is currently strict only when using `--intent-provider rule` or
`--intent-require-wake`.

Wake words:

```text
lola
hey lola
ok lola
लोला
```

Wake parsing now tolerates punctuation such as:

```text
Hey, Lola, open Safari.
```

### Intent Recognition

The rule parser is available when strict deterministic wake parsing is useful:

```bash
--intent-provider rule
```

The Ollama parser is the default and is available for natural-language commands:

```bash
--intent-provider ollama
--ollama-model qwen2.5:14b
--ollama-host http://localhost:11434
--ollama-timeout 8
```

It calls Ollama's local `/api/chat` endpoint with a structured JSON schema and
validates the response before returning an intent. Valid responses become a
`tool_plan` intent with allowlisted steps such as:

```text
open_brave_browser -> open_gmail
```

If Ollama is down, times out, emits invalid JSON, or proposes a disallowed tool,
Lola falls back to the rule parser. Tool-plan execution is not wired yet; dry
run output is the intended way to evaluate whether the model understands real
ASR transcripts. By default, Ollama parsing does not require a wake prefix, so
phrases like `Can you open Brave browser?` can be parsed while wake/audio
reliability is still being improved. Add `--intent-require-wake` to require the
same wake prefix before calling Ollama.

Operational requirement:

```bash
ollama serve
ollama pull llama3.2:3b
```

If `llama3.2:3b` is not installed, use one of the observed local models:

```bash
--ollama-model qwen2.5:14b
--ollama-model qwen3.5:latest
```

## Useful Commands

List devices:

```bash
uv run lola --list-devices
```

Probe mic levels:

```bash
uv run lola --mic-probe 8 --debug-audio --device 0
```

Run with mic and faster-whisper:

```bash
uv run lola --input mic --model base --model-device cpu --compute-type int8 \
  --debug-audio --device 0
```

Run with adaptive VAD:

```bash
uv run lola --input mic --model base --model-device cpu --compute-type int8 \
  --debug-audio --device 0 \
  --vad-mode adaptive --noise-multiplier 5
```

Run with denoise:

```bash
uv run lola --input mic --debug-audio --device 0 \
  --vad-mode adaptive --noise-multiplier 6 \
  --denoise spectral --denoise-strength 1.0 --denoise-min-gain 0.15 \
  --model base --model-device cpu --compute-type int8
```

Run with Moonshine and Ollama intent parsing:

```bash
uv run lola --input mic --asr-provider moonshine --intent-provider ollama \
  --ollama-model qwen2.5:14b --stream-segments --device 0
```

Run with faster model that worked better:

```bash
uv run lola --input mic --device 0 --debug-audio \
  --model turbo --language en \
  --model-device cpu --compute-type int8 \
  --disable-model-vad
```

Run with Moonshine streaming ASR:

```bash
uv run lola --input mic --asr-provider moonshine --device 0 \
  --moonshine-language en --moonshine-model small-streaming \
  --moonshine-update-interval 0.25 --stream-segments
```

Run with Sherpa streaming ASR:

```bash
uv run lola --input mic --asr-provider sherpa --device 0 \
  --language en --stream-segments \
  --sherpa-tokens /path/to/tokens.txt \
  --sherpa-encoder /path/to/encoder.onnx \
  --sherpa-decoder /path/to/decoder.onnx \
  --sherpa-joiner /path/to/joiner.onnx
```

Run Sherpa with optional neural VAD gating:

```bash
uv run lola --input mic --asr-provider sherpa --device 0 \
  --language en --stream-segments \
  --sherpa-tokens /path/to/tokens.txt \
  --sherpa-encoder /path/to/encoder.onnx \
  --sherpa-decoder /path/to/decoder.onnx \
  --sherpa-joiner /path/to/joiner.onnx \
  --sherpa-vad-model /path/to/silero_vad.onnx
```

Print word timings too:

```bash
uv run lola --input mic --asr-provider moonshine --device 0 \
  --moonshine-model small-streaming --stream-segments \
  --moonshine-word-timestamps
```

## Observations From Testing

- Device `0` was an Airdopes headset mic at 16 kHz.
- Device `2` was the MacBook Pro microphone at 48 kHz.
- We fixed `--device 0` parsing so numeric device IDs are passed as integers.
- VAD is working: it starts on speech, buffers the utterance, and emits to ASR.
- The debug output includes ASR elapsed time:

```text
asr: transcript elapsed=...s language=en text='...'
```

- `turbo` produced better output than `base`, but latency is still too high.
- Moonshine streaming ASR is producing clearer transcripts than the
  faster-whisper batch path in early local testing.
- With Moonshine, `--stream-segments` prints partial and final phrases as they
  are emitted by Moonshine.
- Heavy nearby human speech remains a problem.

## Current Limitations

1. faster-whisper ASR is batch-per-utterance, not streaming.
2. Moonshine streaming ASR is currently wired for microphone input, but still
   needs real noisy-room benchmarking.
3. CPU faster-whisper can be slow, especially on larger models.
4. Spectral denoise does not solve competing human speech.
5. VAD cannot identify the speaker. Lola's RMS VAD only sees energy/noise
   floor, and Moonshine's speech segmentation still does not prove the speaker
   is the enrolled user.
6. No speaker verification or target-speaker extraction exists yet.
7. MacBook mic at 48 kHz needs resampling before reliable use with
   faster-whisper.

## Likely Next Steps

### Latency

- Benchmark `turbo`, `tiny`, `base`, `distil-large-v3`, and maybe `large-v3`.
- Benchmark Moonshine `tiny-streaming`, `small-streaming`, and
  `medium-streaming`.
- Try `--language en` to skip language detection when appropriate.
- Keep `--disable-model-vad` when external VAD is already good.
- Reduce `--silence-ms` from `700` to `300-400`.
- Consider pseudo-streaming: transcribe rolling windows and commit stable text.
- Benchmark `whisper.cpp` on Apple Silicon for local runtime performance.

### Noisy Human-Speech Environment

The realistic next layer is speaker awareness:

```text
VAD -> speaker verification / target-speaker gate -> ASR
```

Options to investigate:

- Speaker verification using an enrolled voice sample.
- Speaker diarization / embeddings.
- Target-speaker extraction.
- Closer headset or directional mic.

In a call-center environment with a single mic, model choice alone is unlikely
to fully solve nearby competing speech.

## Verification

Latest test suite passed:

```bash
.venv/bin/python -m unittest discover -v
```

Current count: 14 tests.
