# Qwen3 ROCm fake quantization ablation

`qwen3_rocm_fake.py 12` simulates per-row INT8 weight and per-token activation
quantization in Hugging Face Qwen3-0.6B-Base using ROCm/PyTorch float32. It
measures teacher-forced NLL on 12 SQuAD prompts, 2292 tokens. Lower is better.

| Linear families | Weights | Activations | NLL |
|---|---|---|---:|
| none | float | float | 1.78973 |
| MLP gate/up | int8 | float | 1.86063 |
| MLP gate/up | float | int8 | 1.80825 |
| MLP gate/up | int8 | int8 | 1.85632 |
| all | int8 | float | 1.86279 |
| all | float | int8 | 1.83459 |
| all | int8 | int8 | 1.88507 |

On these inputs, quantizing gate/up weights explains much of the NLL increase,
and the effects are nonadditive. This is a round-trip fake-quant simulation,
not CT2 GEMM, and NLL does not establish a cause for greedy SQuAD F1. The
earlier CPU simulation has the same 1.7897 baseline but reports different
quantized NLL (gate/up both 1.8419, all both 1.8537); the reason for that
discrepancy is not isolated. Small changes in values around quantization
boundaries may be amplified; this remains a hypothesis.

Run from `full-e2e-test` with locally cached model and dataset:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/qwen3_rocm_fake.py 12
```
