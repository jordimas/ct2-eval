# Gemma 3 weight versus activation ablation

ROCm gfx1151, CT2 4.9.3, three cached long-task prompts shortened to 256 and
2048 tokens. Compare float32-saved weights with float32 compute, INT8-saved
weights dequantized at load and evaluated in float32 (weight-only), and the
same INT8 weights with `int8_float32` compute (weights and activations). All
use greedy generation and identical prompt tokens. Their effective compute
types were checked.

| Document, prompt length | First difference: weight-only | First difference: weight + activation | First-token logit RMSE: weight-only / both |
|---|---:|---:|---:|
| 0, 256 | none in 32 | none in 32 | 0.102 / 0.422 |
| 0, 2048 | 27 | 27 | 0.096 / 0.370 |
| 1, 256 | 11 | 6 | 0.091 / 0.367 |
| 1, 2048 | 2 | 2 | 0.095 / 0.320 |
| 2, 256 | none in 32 | 3 | 0.140 / 0.416 |
| 2, 2048 | 1 | 1 | 0.117 / 0.365 |

INT8 compute increases first-token logit error about 3–4 times, but weight
quantization alone also changes the greedy continuation on all three long
prompts. The early long-prompt differences here cannot be blamed only on
activation quantization. This small, nonrepresentative sample does not quantify
quality loss or establish that a context-length-specific bug exists.

## Layer-family simulation

`gemma_family_probe.py` separately fake-quantizes HF linear families on ROCm
using per-row symmetric weights and per-token symmetric activations. It uses
float GEMM and PyTorch attention, so it is not the CT2 implementation; the
embeddings remain float. On document 0 at 2048 tokens, all family ablations
kept the same first greedy token. Logit RMSE for weight-only / weight+activation
was QKV 0.045 / 0.128, attention output 0.023 / 0.072, MLP gate/up 0.044 /
0.136, MLP down 0.056 / 0.297, and head 0.024 / 0.109.

On document 2 after one shared reference token, the float model's top-two
margin was 0.1113, matching the CT2 float comparison. Weight-only quantization
of each family individually preserved the choice. Quantizing weights and
activations of the MLP down family alone changed it (RMSE 0.354), as did the
head alone (RMSE 0.101); the other families preserved it in this experiment.
This establishes multiple plausible contributors for that sensitive choice,
not a CT2-level diagnosis or a claim that either family alone explains the
end-to-end quality loss. Family errors are not additive.

The saved `run/gemma3-int8` file contains some nonquantized values as BF16;
all 157 of those values arrays match the float32-converted copy bit-for-bit
after BF16-to-float32 expansion. All other nonquantized same-type arrays and
metadata are identical. Its quantized values also match a freshly converted
`int8_float32` artifact made with the matching converter. The tool
`compare_artifacts.py` compares serialized metadata and same-dtype values.

## Artifact pitfall

The separate `full-e2e-test/.venv` converter and the ROCm-build converter both
report CT2 4.9.3 but have different code: the former omitted `absolute_window`
in 22 Gemma3 sliding-attention layers in a fresh conversion. Comparing that
conversion with the existing float model caused huge long-context differences,
including a first-token change on all three long prompts, even with dequantized
weights. Do not mix artifacts made by these converter builds when attributing
loss to INT8. The existing float32/INT8 models used above have matching
`absolute_window` metadata. This finding describes these local artifacts and
builds, not an attribution to a published CT2 release.

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/gemma_weight_activation.py
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/gemma_family_probe.py 2 1
python3 investigations/int8-analysis/compare_artifacts.py run/gemma3-float32/model.bin run/gemma3-int8/model.bin
```
