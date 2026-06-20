# Lola Commands

Copy/paste commands for the current build.

## Install

```bash
uv sync
```

## Console Demo

Use this before testing microphone input:

```bash
uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --debug-intent
```

Try:

```text
open Brave Browser
open Gmail in Brave and search for emails from Rahul
send Hi to Pranjal on Slack
open Finder and search for passport
```

## Voice Demo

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

If background speech triggers too easily:

```bash
uv run lola --input mic \
  --asr-provider parakeet \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --vad-mode silero \
  --silero-start-probability 0.65 \
  --silero-stop-probability 0.40 \
  --debug-audio \
  --debug-intent \
  --device 0
```

## Mic Debugging

List input devices:

```bash
uv run lola --list-devices
```

Probe levels:

```bash
uv run lola --mic-probe 5 --debug-audio --device 0
```

Run with a fake transcript while still testing microphone segmentation:

```bash
uv run lola --input mic \
  --mock-transcript "open Brave Browser" \
  --tools peekaboo \
  --agent-max-steps 4 \
  --debug-audio \
  --device 0
```

## Local Ollama Planner

```bash
uv run lola --input console \
  --intent-provider ollama \
  --ollama-model qwen2.5:14b \
  --ollama-timeout 60 \
  --tools peekaboo \
  --agent-max-steps 8 \
  --debug-intent
```

## Sherpa Experiment

Sherpa requires local ONNX model files:

```bash
uv run lola --input mic \
  --asr-provider sherpa \
  --device 0 \
  --stream-segments \
  --sherpa-tokens /path/to/tokens.txt \
  --sherpa-encoder /path/to/encoder.onnx \
  --sherpa-decoder /path/to/decoder.onnx \
  --sherpa-joiner /path/to/joiner.onnx
```

## Tests

```bash
uv run python -m unittest discover -v
```
