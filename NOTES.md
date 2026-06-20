# Lola Status Notes

## Goal

Build a local-first, always-on voice agent for computer use. The current focus
is the speech pipeline:

```text
microphone -> VAD -> optional denoise -> ASR -> wake word -> intent -> tool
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
- Tool execution currently supports dry-run and AppleScript.

The faster-whisper path is not streaming ASR. It waits for VAD to finish an
utterance, then transcribes the whole utterance. The Moonshine path uses
Moonshine's streaming microphone API and emits completed streamed phrases into
the same wake/intent pipeline.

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
