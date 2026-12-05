# Whisper benchmark

Compares whisper.cpp, HF transformers and CTranslate2 on `medium` and `large-v3`, beam 5 by default (`--beams 1,5` for more), using the first ~2 minutes of the FLEURS test split (`en_us`, English only). Reports WER, average time over `--runs` runs with its standard deviation, and RTF.

## Setup

`make` alone only lists the targets.

```sh
make build-whisper-cpp    # clone and build whisper.cpp (GPU backend auto-detected)
make whisper-cpp-models   # download the ggml models and quantize them to q8_0 (int8)
make install-ct2          # CTranslate2 4.9.1
make ct2-models           # convert the Whisper models to CTranslate2
```

- `make install-ct2 CT2_VERSION=x.y.z` installs another PyPI version; `CT2_WHEEL=path/to/file.whl` installs a local wheel.
- `BACKEND=cpu|cuda|hip|vulkan` overrides the whisper.cpp GPU backend.
- `MODELS="medium large-v3"` selects the models.

## Run

```sh
uv run bench.py                  # every available device (cpu, cuda)
uv run bench.py --device cpu     # or --device cuda
```

Each engine runs every compute type it supports (`--compute int8` to restrict):

| device | whisper.cpp | HF transformers | CTranslate2 |
|---|---|---|---|
| cpu | fp16 weights, int8 (q8_0) | fp32, int8 (torch dynamic quantization) | fp32, int8 |
| cuda | fp16, int8 (q8_0) | fp16 | fp16, int8 |

Options: `--backends cpp,hf,ct2` (`ct2@4.9.2` also checks the installed CTranslate2 version, to compare versions via `uv run --with ctranslate2==4.9.2 bench.py --backends ct2@4.9.2`), `--models`, `--beams`, `--langs`, `--seconds`, `--threads`, `--runs`.

The console shows progress only. Results go to `results/`:
- `results.json`: hardware, software versions, settings and results.
- `results.html`: one table per device and compute group (`int8`, `float`), engines side by side with WER, time and RTF.
- Transcripts, one file per run.

## sherpa-onnx (opt-in)

Not part of the default local run (the CI workflow does include it). `make install-sherpa sherpa-models`, then `uv run bench.py --backends sherpa` (or `--backends cpp,ct2,sherpa`). CPU only, fp32 and int8, greedy search only (always reported as beam 1).
