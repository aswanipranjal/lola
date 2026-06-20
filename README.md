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
5. `IntentParser` requires a wake prefix such as `lola` or `hey lola`.
6. `ToolExecutor` executes the parsed intent with either dry-run logging or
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

## ASR Providers

Lola currently has two microphone ASR paths:

| Provider | Command flag | VAD / segmentation | Best use |
| --- | --- | --- | --- |
| faster-whisper | `--asr-provider faster-whisper` | Lola's `MicrophoneASR` uses `fixed` or `adaptive` RMS VAD, then sends complete utterances to faster-whisper. faster-whisper can also run its internal Silero VAD filter inside transcription unless `--disable-model-vad` is set. | Multilingual Whisper baseline and batch accuracy checks. |
| Moonshine | `--asr-provider moonshine` | Moonshine's `MicTranscriber` owns streaming capture, VAD, and phrase segmentation. Lola receives partial/final transcript events and routes completed phrases through wake/intent parsing. | Lower-latency English command experiments. |

Provider-specific implications:

- `--vad-mode`, `--start-threshold`, `--stop-threshold`, `--noise-multiplier`,
  and `--denoise` apply to the faster-whisper path only.
- Moonshine ignores Lola's RMS VAD because it runs its own streaming
  segmentation internally.
- `--moonshine-update-interval` controls how often Moonshine emits transcript
  updates while speech is ongoing.
- The wake phrase is still handled by Lola for both providers. Say commands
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

## Proposed Architecture

The durable shape should stay modular:

- Audio input: microphone capture, device selection, echo cancellation.
- VAD: local voice activity detection to avoid constant ASR work.
- ASR: multilingual local transcription backend.
- Wake/command gate: decides whether a segment is meant for the agent.
- Intent parser: maps text to structured actions.
- Planner: handles multi-step tasks and asks for confirmation when needed.
- Tool executor: AppleScript, Talon, shell, browser, or app-specific APIs.
- Safety ledger: logs every recognized command and tool invocation locally.

## ASR Direction

Good local candidates:

- `faster-whisper`: Python-friendly, CTranslate2-based, has integrated Silero
  VAD support and language detection from Whisper.
- `moonshine-voice`: local streaming ASR optimized for live voice interfaces;
  currently most useful for English command latency experiments.
- `whisper.cpp`: strong fit for local macOS deployment and quantized models.
- Native macOS Speech: good latency, but local/multilingual behavior and
  privacy guarantees need careful validation.

The current implementation supports `faster-whisper` as the batch ASR baseline
and `moonshine-voice` as the first streaming ASR backend. Keep `whisper.cpp` as
a later benchmark target if packaging and Apple Silicon runtime performance
become more important than Python iteration.

## Next Milestones

1. Calibrate VAD thresholds against real microphone audio.
2. Add a Talon executor for reliable clicks and app-context commands.
3. Add a command confirmation policy for destructive actions.
4. Add a local event log for transcripts, intents, and tool results.
5. Benchmark `base`, `small`, and `distil-large-v3` for latency and accuracy.
