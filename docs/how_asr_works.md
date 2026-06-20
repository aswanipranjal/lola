# How Lola Audio And ASR Work

This document explains how microphone sound becomes text in Lola.

## Sample Rate

A microphone measures air pressure changes over time. `sample_rate` is the
number of measurements per second.

Lola processes ASR audio at:

```text
16000 samples per second
```

16 kHz is common for speech ASR because speech information mostly sits below
8 kHz, and by Nyquist a 16 kHz stream can represent frequencies up to 8 kHz.
It also reduces CPU and memory compared with 44.1 or 48 kHz.

Many macOS microphones, including built-in MacBook microphones, capture
natively at 48 kHz. Lola separates:

- `capture_sample_rate`: the hardware stream rate, often 48 kHz.
- `sample_rate`: the processing rate sent to VAD/ASR, normally 16 kHz.

By default, `--capture-sample-rate auto` opens the selected device at its
native/default rate and resamples internally to `--sample-rate 16000`.

## Blocks

Lola reads microphone audio in short blocks:

```text
block_ms = 30
block_size = sample_rate * block_ms / 1000
```

At 16 kHz:

```text
16000 * 30 / 1000 = 480 samples
```

So every processing block is about 30 ms of audio.

## Float Samples

Microphone hardware usually captures PCM audio. A common raw format is signed
16-bit integer samples:

```text
-32768 to +32767
```

Lola opens the `sounddevice` input stream as:

```text
dtype = float32
channels = 1
```

So Lola receives normalized mono float samples:

```text
-1.0 to +1.0
```

Conceptually:

```text
int16 -32768 -> -1.0
int16      0 ->  0.0
int16  32767 ->  1.0
```

A quiet block may look like:

```python
[0.0001, -0.0002, 0.0003, ...]
```

Speech produces larger amplitude swings:

```python
[0.02, -0.04, 0.06, ...]
```

Clipping is near `1.0` or `-1.0`.

## Mono Audio

Lola requests one channel. ASR generally expects mono speech audio, so stereo
input would be downmixed or avoided.

## VAD

Voice activity detection decides when to start and stop buffering an utterance.
Lola has three VAD modes for the Parakeet microphone path:

- `silero`: neural speech probability. Recommended for noisy-room demos.
- `adaptive`: RMS loudness with an adaptive idle-noise floor.
- `fixed`: RMS loudness with static thresholds.

### Silero VAD

Silero returns a speech probability per audio block. Lola starts recording when
probability stays above `--silero-start-probability` and keeps recording while
probability remains above `--silero-stop-probability`.

Useful defaults:

```bash
--vad-mode silero
--silero-start-probability 0.50
--silero-stop-probability 0.35
```

Raise start probability to reject more background speech. Lower it if Lola
misses your commands.

Silero is speech detection, not speaker verification. It cannot reliably
separate your voice from another loud nearby human voice.

### RMS VAD

RMS is root mean square amplitude:

```text
rms = sqrt(mean(sample * sample))
```

For:

```python
[0.01, -0.01, 0.02, -0.02]
```

The RMS is:

```text
sqrt(mean([0.0001, 0.0001, 0.0004, 0.0004])) = 0.0158
```

Adaptive RMS mode tracks idle noise and derives a dynamic threshold:

```text
effective_start = max(start_threshold, noise_floor * noise_multiplier)
```

Example:

```text
noise_floor = 0.004
noise_multiplier = 8
effective_start = 0.032
```

This helps with steady background noise and low-level room noise. It does not
solve competing speech.

## Utterances

When VAD detects speech, Lola buffers processing-rate blocks until silence or
the max utterance duration. The result is:

```python
AudioUtterance(
    samples=(0.001, -0.002, ...),
    sample_rate=16000,
)
```

## Parakeet ASR

The active ASR path is:

```text
AudioUtterance
-> temporary 16 kHz mono WAV
-> NeMo ASRModel.transcribe()
-> SpeechSegment(text=...)
```

Parakeet is batch ASR in Lola today. It does not emit streaming partials.

The default model is:

```text
nvidia/parakeet-tdt_ctc-110m
```

The first run may download and initialize the model. After the model is loaded,
subsequent utterances are much faster.

## Sherpa ASR

Sherpa is wired as a streaming experiment:

```text
microphone blocks
-> Sherpa streaming recognizer
-> partial/final text events
```

It requires local ONNX model files:

- `tokens.txt`
- `encoder.onnx`
- `decoder.onnx`
- `joiner.onnx`

Sherpa can also use an optional Silero VAD ONNX model.

## End To End

Current microphone demo:

```text
microphone
-> sounddevice InputStream
-> native capture-rate float32 blocks
-> resample to 16 kHz mono blocks
-> Silero/adaptive/fixed VAD
-> buffered AudioUtterance
-> Parakeet transcriber
-> SpeechSegment(text="open brave browser")
-> OpenAI or Ollama planner
-> AgentRuntime
-> ToolExecutor
```

The key point: ASR does not parse "sound" directly. It receives a numerical
waveform, which is a sequence of normalized amplitude samples over time. The
sample rate tells the model how much real time those numbers represent.
