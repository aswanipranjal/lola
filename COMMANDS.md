uv run lola --input mic --asr-provider faster-whisper \
    --model base --model-device cpu --compute-type int8 \
    --language en --debug-audio --device 0 \
    --vad-mode adaptive --noise-multiplier 6 \
    --start-threshold 0.015 --stop-threshold 0.010

# If the room is very noisy, try spectral cleanup too:

  uv run lola --input mic --asr-provider faster-whisper \
    --model base --model-device cpu --compute-type int8 \
    --language en --debug-audio --device 0 \
    --vad-mode adaptive --noise-multiplier 6 \
    --denoise spectral --denoise-strength 1.0 --denoise-min-gain 0.15

# Smaller local Parakeet model through NeMo. This is batch utterance ASR,
# not streaming partial transcription.

  uv run lola --input mic --asr-provider parakeet \
    --parakeet-model nvidia/parakeet-tdt_ctc-110m \
    --parakeet-device cpu \
    --language en --debug-audio --device 0 \
    --vad-mode adaptive --noise-multiplier 6
