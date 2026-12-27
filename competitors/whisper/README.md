# Whisper benchmark

Compares whisper.cpp, HF transformers and CTranslate2 on `medium` and `large-v3`, beam 5 by default (`--beams 1,5` for more), using the first ~2 minutes of the FLEURS test split (`en_us`, English only). Reports WER, average time over `--runs` runs with its standard deviation, and RTF.

## Setup

`make` alone only lists the targets.

```sh
make build-whisper-cpp    # clone and build whisper.cpp (GPU backend auto-detected)
make whisper-cpp-models   # download the ggml models and quantize them to q8_0 (int8)
make install-ct2          # CTranslate2 4.9.3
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

Options: `--backends cpp,hf,ct2` (`ct2@4.9.3` also checks the installed CTranslate2 version, to compare versions via `uv run --with ctranslate2==4.9.3 bench.py --backends ct2@4.9.3`), `--models`, `--beams`, `--langs`, `--seconds`, `--threads`, `--runs`.

The console shows progress only. Results go to `results/`:
- `results.json`: hardware, software versions, settings and results.
- `results.html`: one table per device and compute group (`int8`, `float`), engines side by side with WER, time and RTF.
- Transcripts, one file per run.

## sherpa-onnx (opt-in)

Not part of the default local run (the CI workflow does include it). `make install-sherpa sherpa-models`, then `uv run bench.py --backends sherpa` (or `--backends cpp,ct2,sherpa`). CPU only, fp32 and int8, greedy search only (always reported as beam 1).

### ONNX Runtime on CUDA

Use a separate Python 3.10 environment with CUDA 12, cuDNN 9 and the benchmark's
audio and scoring dependencies. The tested versions were torch 2.8.0,
transformers 4.55.4, optimum 2.3.1, optimum-onnx 0.1.0, onnx 1.23.2,
onnxruntime-gpu 1.23.2 and NumPy 2.x. Keep the CUDA libraries on the loader path.

```sh
python export_ort.py medium large-v3
python bench.py --device cuda --backends ort --beams 5
python -I summary.py results/results.json
```

The FP16 backend uses Transformers generation with ONNX Runtime I/O binding.
It checks the CUDA provider for each graph and disables session fallback.
ONNX Runtime can still schedule individual operations such as shape calculations on CPU.

## OpenVINO GenAI on CPU

```sh
uv run --with openvino-genai==2026.5.1.0 bench.py --device cpu --backends openvino --models medium --beams 1,5
```

The first run downloads pinned OpenVINO exports from Hugging Face for tiny, base, small, medium, large-v2, large-v3 or large-v3-turbo. FP16 and INT8 describe the exported weights. OpenVINO selects CPU kernels at runtime. Use `--compute int8` to run just the INT8 export.

CI runs OpenVINO in a separate process on Linux, Windows x64 and macOS. Windows ARM lacks a compatible wheel. Each pipeline uses one stream and the requested thread count. Timing includes feature extraction and transcription of the same 30-second windows as CTranslate2, excluding model download, compilation and warm-up.

Use Python 3.11 or newer for OpenVINO. Each beam size gets a fresh pipeline and warm-up. If the ARM CPU plugin rejects a beam-search MatMul operation, the benchmark warns and omits that measurement.
