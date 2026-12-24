# Qwen3 INT8 SQuAD investigation

## Paired real CT2 outputs

Same first 100 SQuAD examples, prompts, greedy decoding, model artifacts and
evaluation as the original run; CT2 4.9.3 ROCm build. The CPU control used
the same build with `int8_float32`, the effective compute type reported by the
original run. ROCm runs are explicitly requested compute types.

| Device | Saved weights | Compute | SQuAD F1 |
|---|---|---|---:|
| ROCm | float32 | float32 | 86.495 |
| ROCm | int8 | float32 (dequantized weights) | 84.781 |
| ROCm | int8 | int8_float32 | 79.359 |
| CPU | int8 | int8_float32 | 80.000 |

The original CPU failure reproduces. The same saved INT8 model shows a 1.714
point drop under ROCm float32 compute, then a further 5.422 point drop under
INT8 compute. The experiments implicate weight quantization and
activation/integer computation, but cannot attribute their interaction to an
individual layer. CPU and ROCm INT8 outputs differ on 16 of 100 questions, so
their F1 scores and examples are not interchangeable. The ROCm float32 score
and all 100 answer strings match the cached HF float32 outputs.

The CPU INT8 answers differ from ROCm float32 answers on 11 questions; ten
lower F1 and none increase it. The 6.495 point drop divides as follows for
these 100 examples:

* 3.495 points: seven longer answers contain a reference string but receive a
  lower token F1 because they include additional words. Example: `Carolina
  Panthers` becomes `The National Football Conference (NFC) champion Carolina
  Panthers`.
* 1 point: `seven` becomes `7`; this harness does not normalize number words.
* 2 points: two answers are incorrect (`New England Patriots` becomes `The
  Broncos`, and `5` becomes `2½`).

Thus the metric is sensitive to answer format, but the drop is not entirely a
scoring artifact. These are the first 100 questions, which share contexts;
this is not a representative model-quality estimate. Per-question outputs and
scores are in `qwen3_paired_cpu.json` and `qwen3_paired_cuda.json`.

## Layer probes

On 30 questions, a PyTorch ROCm fake-quantization simulation changes exactly
one answer when all linear layers are quantized. Quantizing only MLP down
projections reproduces the same result and output: the longer Carolina
Panthers answer above. F1 goes from 92.762 to 90.910. This demonstrates one
mechanism, not the cause of the full 100-example CT2 result. The sample uses
correlated questions and simulated floating-point GEMMs. Per-example data are
in `qwen3_rocm_ablation_30.jsonl`.

An independent 12-prompt teacher-forced ROCm fake-quant simulation found NLL
1.7897 for float32, 1.8606 when only gate/up weights were quantized, 1.8083
for gate/up activations alone, and 1.8563 for both. The effects are
nonadditive. Its inputs differ from the 30-question generation probe and NLL
does not determine greedy-answer F1. Details and simulation caveats are in
`qwen3_fake_findings.md`.

## Reproduction

From `full-e2e-test/` with existing converted model directories and HF cache:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/qwen3_ct2_paired.py 100 cuda
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/qwen3_ct2_paired.py 100 cpu int8-only
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/qwen3_rocm_ablation.py 30 none,all,mlp_down
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/qwen3_rocm_fake.py 12
```
