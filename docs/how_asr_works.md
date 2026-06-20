 can you explain the sample rate in the mean while? how is sound converted to float values and parsed
  into ASR? explain to me the technicalities of this


• Sample Rate

  A microphone captures air pressure changes over time. sample_rate is how many measurements per second we
  take.

  In Lola we default to:

  sample_rate = 16000

  That means 16,000 audio samples per second.

  Why 16 kHz?

  - Most ASR models expect 16 kHz mono audio.
  - Human speech is mostly useful below ~8 kHz.
  - By Nyquist, 16 kHz sampling can represent frequencies up to 8 kHz.
  - Lower sample rate means less CPU and less data than 44.1/48 kHz.
  - Whisper/faster-whisper, Sherpa, Moonshine-style ASR paths commonly consume 16 kHz speech audio.

  Your Mac mic may physically run at 48 kHz. Lola can now open the selected
  input device at that native capture rate and resample the audio blocks to
  16 kHz before VAD/ASR. In this split, `capture_sample_rate` describes the
  hardware stream and `sample_rate` describes the processing rate sent to ASR.

  Blocks

  We read audio in chunks, not one sample at a time.

  In Lola:

  block_ms = 30
  block_size = sample_rate * block_ms / 1000

  So:

  16000 * 30 / 1000 = 480 samples

  Every block is roughly 30 ms of audio.

  That means the mic stream gives Lola chunks like:

  [0.0012, -0.0031, 0.0048, ...]  # 480 float samples

  Float Values

  The microphone hardware originally captures integer PCM audio. Common raw formats are 16-bit integers:

  -32768 to +32767

  Those represent waveform amplitude.

  Lola opens the mic stream as:

  dtype="float32"
  channels=1

  So sounddevice gives us normalized floating point samples:

  -1.0 to +1.0

  Conceptually:

  int16 -32768 -> -1.0
  int16      0 ->  0.0
  int16  32767 ->  1.0

  A quiet room might produce values near zero:

  0.0001, -0.0002, 0.0003

  Speech might produce larger values:

  0.02, -0.04, 0.06

  Clipping would be near:

  1.0 or -1.0

  Mono

  We request:

  channels=1

  That means mono audio: one stream of samples.

  If stereo existed, it would be two values per time step:

  left, right, left, right...

  But ASR generally wants mono, so we avoid that and request one channel.

  VAD

  Before ASR, Lola checks whether the block contains likely speech.

  The simple metric is RMS: root mean square amplitude.

  For a block:

  rms = sqrt(mean(sample * sample))

  Example:

  [0.01, -0.01, 0.02, -0.02]

  Squares:

  0.0001, 0.0001, 0.0004, 0.0004

  Mean:

  0.00025

  Square root:

  0.0158

  That gives one loudness number for the block.

  Lola compares RMS to thresholds:

  start_threshold = 0.015
  stop_threshold  = 0.010

  If idle RMS crosses start threshold, Lola starts recording an utterance. It keeps buffering blocks until
  enough silence appears. Then it emits one AudioUtterance.

  So the shape is:

  mic blocks -> RMS/VAD -> buffered utterance

  Adaptive VAD

  With adaptive mode, Lola tracks the idle noise floor.

  If the room noise is around:

  rms = 0.004

  and noise_multiplier = 6, the dynamic start threshold becomes roughly:

  0.004 * 6 = 0.024

  So distant/steady noise is less likely to trigger recording.

  The effective threshold is:

  max(start_threshold, noise_floor * noise_multiplier)

  This helps with background hum or general room noise. It does not reliably separate your voice from
  another nearby human voice.

  ASR Input

  Once VAD emits an utterance, Lola has:

  AudioUtterance(
      samples=(0.001, -0.002, ...),
      sample_rate=16000,
  )

  For faster-whisper:

  audio = np.asarray(utterance.samples, dtype=np.float32)
  model.transcribe(audio, ...)

  So faster-whisper receives a NumPy float32 array at 16 kHz.

  For Parakeet currently:

  AudioUtterance -> temporary 16 kHz WAV -> NeMo model.transcribe()

  Because NeMo’s high-level transcribe API usually expects file paths.

  For Moonshine:

  Moonshine owns more of the mic pipeline itself. Lola gives it device/sample rate settings, and Moonshine
  streams audio internally, then emits partial/final text events back to Lola.

  End To End

  For faster-whisper / Parakeet:

  microphone
  -> sounddevice InputStream
  -> 16 kHz mono float32 blocks
  -> RMS/adaptive VAD
  -> buffered AudioUtterance
  -> ASR model
  -> SpeechSegment(text="open brave browser")
  -> Ollama intent parser
  -> tool executor

  For Moonshine:

  microphone
  -> Moonshine MicTranscriber
  -> Moonshine streaming VAD/ASR
  -> partial/final transcript events
  -> SpeechSegment
  -> intent parser
  -> tool executor

  The key point: ASR does not parse “sound” directly from the microphone hardware. It receives a numerical
  waveform: a sequence of normalized amplitude samples over time. The sample rate tells the model how much
  real time those numbers represent.
