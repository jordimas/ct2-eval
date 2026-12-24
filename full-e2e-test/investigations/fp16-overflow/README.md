# float16 gives empty output for gptneox (pythia-160m) and pegasus-xsum

Found by the e2e suite: CT2 4.9.2 float16 on ROCm (gfx1151) scores 0.0 for both,
and the same happens on CUDA (Tesla T4). Not ROCm-specific, not a conversion bug.

Run from `full-e2e-test/` (needs `run/gptneox-float32` and `run/pegasus-float32`,
made by `python diagnose.py gptneox` / `pegasus`).

| Script | What it shows |
|---|---|
| `1_ct2_depth_bisect.py` | CT2 float16 output is NaN-free for the first 10 layers of pythia-160m and all NaN from 11 layers on |
| `2_pythia_attention_scores.py` | in float32, the max scaled score (q.k/sqrt(d)) is 16460 (layer 8), 30284 (9), **68176 (10)**, 66132 (11); fp16 max is 65504, so layer 10 overflows to inf and softmax gives NaN |
| `3_pegasus_hidden_states.py` | pegasus-xsum encoder hidden states exceed 65504 at layers 14 and 15 (79011, 88704) |
| `4_compute_types.py` | same weights: float16 0.00, bfloat16 pegasus 14.18 / gptneox 1.78, float32 16.19 / 12.29 |

## Conclusion

The weights and conversion are fine (float32 compute matches Hugging Face on CPU
and GPU). These models produce activations outside the float16 range, so any
fp16 implementation that stores them in half precision overflows:

- gptneox: attention logits (after the 1/sqrt(d) scale) reach ~68k. PyTorch SDPA
  does not materialise them in fp16.
- pegasus: the residual stream reaches ~89k. Hugging Face clamps hidden states
  in fp16 (`torch.finfo(float16).max - 1000`); CT2 has no equivalent.

Workarounds: use `bfloat16` (pegasus recovers, gptneox loses accuracy to the
8-bit mantissa) or `float32` / `int8_float32`. Possible upstream improvements:
compute attention scores / softmax in fp32 for fp16 models, and clamp
inf in the encoder residual like Hugging Face does.
