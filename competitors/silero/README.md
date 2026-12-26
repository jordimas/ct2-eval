# Silero VAD benchmark

Compares CTranslate2's `ctranslate2.models.SileroVAD` (CTranslate2 4.9.5) with onnxruntime, which is what faster-whisper uses (`faster_whisper.vad.SileroVADModel`, bundled `silero_vad_v6.onnx`). The goal is to show CTranslate2 is a solid drop-in alternative to faster-whisper's VAD: same speech probabilities, same segments, and speed.

Audio: distinct FLEURS `en_us` test utterances (downloaded into `data/en_us`), `--minutes` of them (default 30, 182 clips, no tiling). Timing is one call on all clips concatenated; accuracy is also checked per clip (one call per utterance, like faster-whisper per file). `--audio file.mp3` benchmarks a real recording instead. CPU, float32, one thread on both sides.

## Setup

```sh
make download-ct2     # wheels from the CI run (CT2_RUN=51632443544), needs gh auth
make install-ct2      # or: make install-ct2 CT2_WHEEL=path/to/ctranslate2-*.whl
make ct2-model        # converts snakers4/silero-vad v6.0 (same weights as faster-whisper's v6)
```

## Run

```sh
uv run --no-sync bench.py [--minutes 10] [--runs 10] [--warmup 2]
```

Reports, per engine: mean time ± std, RTF, speed vs real time, speedup over onnxruntime, max abs probability difference against onnxruntime, % of 32 ms frames where speech/non-speech (> 0.5) agrees, and whether faster-whisper's `get_speech_timestamps` post-processing yields identical segments. Results in `results/results.json`.
