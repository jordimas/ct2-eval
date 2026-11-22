# Whisper benchmark

Compares whisper.cpp, HF transformers and CTranslate2 on `medium` and `large-v3`, beam 1 and 5, using the first ~2 minutes of the FLEURS test split (`en_us`, `es_419`). Reports median time, RTF and WER.

## Setup

`make` alone only lists the targets.

```sh
make build-whisper-cpp    # clone and build whisper.cpp (GPU backend auto-detected)
make whisper-cpp-models   # download the ggml models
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

Options: `--backends cpp,hf,ct2`, `--models`, `--beams`, `--langs`, `--seconds`, `--threads`, `--runs`.

The console shows progress only. Results go to `results/`:
- `results.json`: hardware, software versions, settings and results.
- `results.html`: the results table.
- Transcripts, one file per run.
