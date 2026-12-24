# ROCm precision probe

With CT2 4.9.3 ROCm (gfx1151), the same INT8-saved TinyLlama weights,
30 cached SQuAD items, and greedy decoding, F1 is 75.734 with
`int8_float32`, 68.498 with `int8_float16`, and 77.268 with
`int8_bfloat16`. The bfloat16 measurement was obtained with:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2_gpu_compare.py llama int8_bfloat16
```

Gemma3 yields 90.853, 82.24, and 90.853, respectively; Pegasus ROUGE-L
yields 13.780, 10.03, and 14.313, respectively, in the same comparison.
The float16 results for Gemma3 and Pegasus are from the previous controlled
run. Plain float16 TinyLlama scored 75.54, indicating an interaction with
quantization rather than simply a plain float16 failure.

Bfloat16 has wider exponent range but fewer mantissa bits than float16. Its
recovery suggests investigating float16 range or subnormals, but does not
prove overflow or isolate a layer: different rounding and greedy decoding can
change this small-sample score. Instrument per-operation nonfinite and range
statistics, and compare the same teacher-forced activations and logits.

An instrumented PyTorch fake-quantization simulation on ROCm
(`rocm-int8-ranges.py fp16`, three SQuAD prompts) found no nonfinite values
and no values above 60000 among linear-layer inputs; final logits were finite.
This is not the CT2 execution path and does not check all intermediates; in
particular, PyTorch SDPA can avoid materializing attention scores in float16.

`rocm_logits_probe.py llama 3` compares first generated-token logits on three
identical evaluation prompts. All logits are finite. INT8/FP16 logit RMSE
against INT8/FP32 is 0.190–0.203; INT8/BF16 is 0.211–0.214. On the third
prompt FP32 and BF16 select token 5670, while INT8/FP16 and dequantized FP16
select 951. The FP32 margin between its two top tokens is only 0.040. This
shows that small differences can alter greedy output, and that lower global
logit RMSE need not imply the same selected token.

`rocm_fake_ablation.py` runs a PyTorch fake-quantization simulation for one
evaluation prompt. INT8 applied to all linear layers gives last-token logit
RMSE vs float32 reference of 0.206, 0.202 and 0.195 for FP32, FP16 and BF16
respectively, with the same argmax and finite logits. QKV-only and MLP-down-only
quantization each contribute to the error. This small simulation does not
reproduce a disproportionate FP16 error. It uses float GEMM on round-tripped
INT8 inputs, PyTorch attention, and sequential dtype conversions of model
weights, so it is not a faithful CT2 kernel reproduction.

A separate actual CT2 ROCm run instrumented all 221 Dense calls using
`ct2-dense-trace.cc` as an LD_PRELOAD wrapper. On the first TinyLlama SQuAD
prompt, INT8/FP16 maximum absolute input/output values were 184/188.75; for
INT8/BF16 they were 186/191. All inspected values were finite in both cases.
On the third prompt, where INT8/FP16 and INT8/BF16 picked different tokens,
INT8/FP16 again had 221 calls, maxima 184/188.75, and no nonfinite values.
Some values were subnormal-sized; their influence is unknown. This does not
inspect attention internals, other prompts/models, or earlier operations whose
nonfinites could have been masked. The wrapper changes execution timing and is
a diagnostic only. Full logs are `dense-int8-fp16.log`,
`dense-int8-bf16.log`, and `dense-int8-fp16-2.log`.

Build the wrapper from the CTranslate2 source directory, then run each trace
from `full-e2e-test/` (the `.so` is kept in `/tmp`):

```
g++ -std=c++17 -shared -fPIC -Iinclude -Ibuild/amd /home/jordi/sc/ct2-eval/full-e2e-test/investigations/int8-analysis/ct2-dense-trace.cc -Lbuild/amd -lctranslate2 -ldl -o /tmp/ct2-dense-trace.so
env LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-dense-trace.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-trace-run.py int8_float16 0
env LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-dense-trace.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-trace-run.py int8_bfloat16 0
env LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-dense-trace.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-trace-run.py int8_float16 2
```

The GPU quantizer (`src/ops/quantize_gpu.cu`) computes the per-row maximum in
the activation dtype, then uses float32 for scale and rescaling. The GEMM
output dequantizer (`src/ops/dequantize_gpu.cu`) computes the division in
float32, then casts to the output type before bias and activation. Both the
quantized input and the half-precision residual stream can thus differ between
compute types; this experiment does not identify a defective kernel.
