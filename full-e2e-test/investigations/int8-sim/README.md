# int8 simulation for qwen2, qwen3 and llama (is lm_head the cause?)

`sim_generic.py <hf-id>` generalises `../gpt2-int8/sim.py` to `nn.Linear` models: per-row
int8 weights, per-token dynamic int8 activations, one module family at a time. Metric: mean
per-token NLL on the same 12 SQuAD prompts (400 tokens max). CPU only. Logs: `*.log`.

| | qwen2 (Qwen2.5-0.5B) | qwen3 (Qwen3-0.6B-Base) | llama (TinyLlama, control) | gpt2 (ref.) |
|---|---|---|---|---|
| lm_head tied | yes | yes | no | yes |
| lm_head input max\|x\| / median | 195 / 3.5 (56x) | 108 / 1.8 (58x) | 41 / 1.2 (35x) | 302 / 0.34 (900x) |
| float32 | 1.8164 | 1.7897 | 1.3686 | 2.8379 |
| only qkv | 1.8329 | 1.7793 | 1.3646 | 2.8371 |
| only attn o | 1.8187 | 1.7984 | 1.3639 | 2.8377 |
| only mlp gate/up | 1.8502 | 1.8419 | 1.3525 | 2.8374 |
| only mlp down | 1.8359 | 1.7983 | 1.3608 | 2.8441 |
| only lm_head | 1.8108 | 1.7921 | 1.3725 | 3.6747 |
| all quantized | 1.9113 | 1.8537 | 1.3510 | |
| all except lm_head | 1.9064 | 1.8457 | 1.3505 | 2.8315 |

## Conclusion

The gpt2 explanation does **not** carry over. In qwen2 and qwen3 quantizing only `lm_head`
changes NLL by -0.006 / +0.002, and quantizing everything except `lm_head` gives almost the
same result as quantizing everything (1.9064 vs 1.9113, 1.8457 vs 1.8537). Their final hidden
states have outliers of only about 57x, against about 900x for gpt2. Tied embeddings are
therefore not the cause (hypothesis 1 in int8.md is rejected for qwen); the loss there is
spread over the MLP/qkv layers (qwen2 +0.03 to +0.035 each, qwen3 mlp gate/up +0.05, all
together +0.10 and +0.06).

Caveat: the simulation shows only small NLL changes (qwen2 +5%, qwen3 +3.6%, llama -1.3%
i.e. noise), and does not reproduce the F1 drops (qwen3 86.5 -> 80.0 on CPU) by itself; NLL
is a coarse proxy for greedy-generation F1. Not simulated: CT2's actual kernels (e.g. u8
shift in the oneDNN/ruy paths).
