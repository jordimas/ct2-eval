# Whisper benchmark

Compares whisper.cpp, HF transformers and CTranslate2 on `medium` and `large-v3`, beam 1 and 5, using the first ~2 minutes of the FLEURS test split (`en_us`, `es_419`). Reports median time, RTF and WER.

## Setup

```sh
make                # build whisper.cpp (backend auto-detected) and download ggml models
make install-ct2    # CTranslate2 4.9.1; or CT2_VERSION=x.y.z, or CT2_WHEEL=path/to/file.whl
make ct2-models     # convert the Whisper models to CTranslate2
```

`BACKEND=cpu|cuda|hip|vulkan` overrides the whisper.cpp GPU backend; `MODELS="medium large-v3"` selects models.

## Run

```sh
uv run bench.py                  # every device available (cpu, cuda); or --device cpu / cuda
```

Options: `--backends cpp,hf,ct2`, `--models`, `--beams`, `--langs`, `--seconds`, `--threads`, `--runs`.

Prints progress only and writes `results/results.json` (hardware, software versions, settings, results) and `results/results.html` plus transcripts in `results/`.
