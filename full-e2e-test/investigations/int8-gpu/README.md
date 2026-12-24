# GPU int8_float16 failures: conversion or inference?

`diagnose_int8.py` is `diagnose.py` with an int8 matrix (weights saved as float32 or int8,
loaded with several compute types). Run with the ROCm venv
(`/home/jordi/sc/CTranslate2/build/amd/venv`, CT2 4.9.3, gfx1151), `--n 30`, 2 threads, via
`run_all.sh <models>`. Raw output: `<model>.txt`. HF reference runs on CPU float32.
`ONLY_CUDA=1` skips the CPU rows and the HF reference (see "Harness note").

| Weights | Device | Compute | llama F1 | gemma3 F1 | whisper WER (lower=better) | pegasus ROUGE-L |
|---|---|---|---|---|---|---|
| HF float32 | cpu | float32 | 73.68 | 90.58 | 9.11 | 12.35 |
| float32 | cpu | float32 | 73.68 | 90.58 | 8.93 | 14.46 |
| float32 | cuda | float32 | 73.68 | 90.58 | 8.93 | 14.46 |
| float32 | cuda | float16 | 75.54 | **0.00** | 8.93 | **0.00** |
| float32 | cuda | int8_float16 | **68.50** | **82.24** | 9.29 | **10.03** |
| int8 | cpu | int8 | 72.20 | 90.85 | 8.56 | 13.38 |
| int8 | cpu | float32 (dequantized weights) | 75.54 | 90.85 | 8.74 | 13.74 |
| int8 | cuda | float16 (dequantized weights) | 75.54 | **0.00** | 8.74 | **0.00** |
| int8 | cuda | int8_float16 | **68.50** | **82.24** | **10.75** | **10.03** |

## Conclusions

- **Not conversion.** float32 weights on cpu and cuda float32 are identical to each other (and
  equal to HF for llama and gemma3). Int8-saved weights dequantized to float32 on CPU
  (weights-only quantization) score as well as or better than float32 for all four models, so
  per-row int8 weight quantization costs nothing measurable at n=30.
- **Inference, GPU int8_float16 compute path.** The same int8 weights lose 7 points (llama),
  8 (gemma3), 3.6 ROUGE-L (pegasus) and ~2 WER (whisper) on cuda/int8_float16 compared with
  dequantized weights. CPU int8 compute (activation quantization included) is much milder
  (llama -1.5 to -3.3, gemma3 +0.3, pegasus -0.4 vs the same weights in float, whisper -0.2),
  so the GPU path is worse than the CPU one on the same weights.
- llama and pegasus score identically with float32-saved and int8-saved weights on cuda
  int8_float16, i.e. load-time and converter-time quantization agree. whisper differs (9.29 vs
  10.75 WER); at n=30 that may be noise, not investigated.
- **float16 overflow** explains only the plain `float16` 0.0 for gemma3 and pegasus
  (empty output, see `problems.json`). It does not explain int8_float16: gemma3 and pegasus
  produce non-empty, reasonable output there, so the drop is a precision/quantization problem,
  not overflow. Why int8_float16 avoids the float16 overflow is not determined.
- Not separated here: which layer of the GPU path hurts (activation quantization of the output
  projection as for gpt2 on CPU, or something specific to the ROCm int8 GEMM). Next probe:
  make the output projection skip activation quantization and compare.

## Harness note

For pegasus, the CT2 GPU rows failed with `no ROCm-capable device is detected` whenever they ran
in the same process after the HF CPU reference (`pegasus_run1_gpu_unavailable.txt`,
`pegasus_cuda_failed_after_hf.txt`); a fresh process works. The pegasus GPU numbers come from
`ONLY_CUDA=1` (`pegasus_cuda.txt`, rougeL does not use the HF output). Not seen for
llama, gemma3 or whisper.
