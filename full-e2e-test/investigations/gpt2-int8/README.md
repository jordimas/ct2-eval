# gpt2 int8 quality loss (SQuAD F1 2.4 vs 17.9 on CPU, 2.8 on GPU)

Probes (run with the eval venv): `probe.py <ct2 dirs>`, `sim.py`, `head.py`.
Metric: mean per-token NLL on 12 SQuAD-style prompts (400 tokens max), HF float32 = 2.8379.

| Setup | NLL |
|---|---|
| CT2 float32 | 2.8379 (identical to HF: conversion is fine) |
| CT2 int8-saved weights loaded as float32 (weights quantization only) | 2.9054 |
| CT2 int8 / int8_float32 compute | 3.6790 |

Simulating CT2's scheme in HF (per-row int8 weights, per-token dynamic int8 activations),
one module family at a time: qkv 2.8371, attn proj 2.8377, mlp fc 2.8374, mlp proj 2.8441,
**lm_head (tied wte) 3.6747**. Everything quantized except lm_head: **2.8315**.
The simulation reproduces CT2's 3.679, so the output projection is the cause.

Why: the final hidden state (input of lm_head) has huge outlier channels:
max|x| 301.7 vs median 0.335 (ratio ~900), top channels 496, 430, 36. A per-token
int8 scale set by the outlier crushes the other channels. Weights alone cost little
(2.9030); activations alone reproduce most of the damage (3.6102).

Open question: do other tied-embedding models (qwen2/3, gemma) lose quality for the same
reason? They drop 3-7% under int8 on CPU while untied TinyLlama loses 0.4%. Not tested.
Possible fix: keep the output projection's activations in float for int8 modes.
