# Qwen3 mixed precision probe

This temporary LD_PRELOAD experiment retains selected matrices from the
float32-saved model while CT2 4.9.3 loads all other quantizable matrices as
INT8 with `int8_float32` compute. It changes no CTranslate2 files. The wrapper
logged all 84 Qwen3 gate, up and down matrices for the full-MLP selection.
It is a diagnostic, not a production implementation or supported API.

On ROCm gfx1151, 100 SQuAD prompts, two CPU threads, greedy decoding and
batch size 4, using the same float32-saved model:

| Mode | F1 | Generation time | Process peak RSS |
|---|---:|---:|---:|
| All eligible matrices INT8 | 79.3585 | 131.15 s | 3309244 KiB |
| All MLP matrices float32 | 83.2779 | 134.85 s | 3311736 KiB |
| MLP down matrices float32 | 83.5667 | 81.30 s | 3307764 KiB |
| MLP gate/up matrices float32 | 81.4255 | 118.46 s | 3306912 KiB |

The baseline F1 matches the separately saved-INT8 ROCm result for these inputs.
The full-MLP run's output was returned in tool output and its per-item data was
truncated; paired confidence intervals therefore cannot be computed for this
run. Timing was measured once, without a separate warmup, under shared load;
the difference is not a reliable benchmark. RSS is host process memory and
does not quantify GPU memory. Full-precision MLP retains original weights and
skips both weight and activation quantization in these layers, so this test
does not separate those effects.

For down-only versus baseline, 16 outputs changed, eight samples improved and
three worsened; paired mean F1 change was +4.2082 points, with a 10,000-resample
paired bootstrap 95% interval of -0.30 to +8.97 points. The saved per-example
outputs are in `qwen3-hybrid-cuda-none.log` and `qwen3-hybrid-cuda-down.log`.
Times differ substantially with system load; the down-only time cannot be
interpreted as a reliable speedup.

Qwen3-0.6B has 28 layers with hidden width 1024 and intermediate width 3072.
Keeping the down matrices float32 instead of INT8 increases raw weight storage
by approximately 252 MiB; keeping all three MLP matrices adds approximately
756 MiB. Keeping gate/up adds approximately 504 MiB. These estimates omit
scales, padding, and runtime overhead. Gate/up time is likewise a single
measurement under shared load and is not a reliable benchmark.

On CPU, the same 100 questions and `int8_float32` compute gave 80.0001 F1
with all eligible matrices INT8, 82.4222 with only the down projections in
float32, and 82.8113 with all MLP matrices float32.
Float32 HF scored 86.4952; the 5% relative cutoff is 82.1705. Seven example
scores improved and four worsened. A simple paired-question bootstrap yielded
an approximate 95% interval of -2.01 to +7.92 F1 points for the improvement;
questions share contexts, so this is not a representative uncertainty bound.
For down-only versus baseline, six scores improved and two worsened, with
bootstrap interval -1.04 to +6.08 points under the same caveat. One changed
answer was `15–1` versus `15-1`, which the current scorer treats differently.

Single cold generation runs took 192.14 s (INT8), 207.00 s (down-only), and
246.46 s (float MLP),
but concurrent CPU work and an overlapping duplicate run make this unsuitable
as a performance comparison. Peak host RSS was 3657732 vs 4451684 KiB; it
includes loading and is not isolated model memory. The original FP32 MLP
matrices total 1008 MiB versus 252 MiB for their INT8 values, an additional
756 MiB before scales, packing, and allocator overhead.

Build the wrapper from the CTranslate2 checkout and run from `full-e2e-test/`:

```
g++ -std=c++17 -shared -fPIC -Iinclude -Ibuild/amd /home/jordi/sc/ct2-eval/full-e2e-test/investigations/int8-analysis/ct2-hybrid.cc -Lbuild/amd -Wl,--no-as-needed -lctranslate2 -ldl -o /tmp/ct2-hybrid.so
env CT2_PROBE_GROUP=none LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-hybrid.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-hybrid-run.py qwen3 cuda 100
env CT2_PROBE_GROUP=mlp LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-hybrid.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-hybrid-run.py qwen3 cuda 100
env CT2_PROBE_GROUP=down LD_LIBRARY_PATH=/home/jordi/sc/CTranslate2/build/amd LD_PRELOAD=/tmp/ct2-hybrid.so /home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-hybrid-run.py qwen3 cpu 100
```

`CT2_PROBE_GROUP` also accepts `gate_up` and `down`. The wrapper matches
variable names and relies on an internal C++ symbol and the saved float32
weights. It must not be used as a general runtime setting.
