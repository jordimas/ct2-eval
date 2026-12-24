# int8 quality problems

Findings from the full e2e run on CTranslate2 4.9.3 (CPU `float32`/`int8`, ROCm
`float16`/`int8_float16`, 100 samples, HF float32 as reference, 5% tolerance).
The CPU run was still in progress when this was written (encoders and `t5gemma2` pending).

In every case below the `float32` run on CPU matches HF exactly, so the converter and
the model code are correct. The loss comes from the int8 compute path.

## Results

| Case | CPU int8 | GPU int8_float16 | HF ref |
|---|---|---|---|
| gpt2 (F1) | **2.40 FAIL** | **2.76 FAIL** | 17.90 |
| llama (F1) | 72.50 | **66.48 FAIL** | 72.80 |
| qwen2 (F1) | 78.70 | 79.51 | 81.63 |
| qwen3 (F1) | **80.00 FAIL** | 83.56 | 86.50 |
| gemma2 (F1) | 86.10 | 84.93 | 85.30 |
| gemma3 (F1) | 74.26 | **69.65 FAIL** | 76.67 |
| gemma2_long (token_agree) | **24.3 FAIL** | **54.9 FAIL** | 100 |
| gemma3_long (token_agree) | **51.3 FAIL** | **36.5 FAIL** | 100 |
| wav2vec2bert (transcripts differing from HF) | **11.0% FAIL** (max 5%) | **FAIL** (mismatch check) | |
| whisper (WER) | 10.96 | **12.00 FAIL** | 11.04 |
| pegasus (ROUGE-L) | 15.94 | **7.66 FAIL** | 14.91 |
| distilbert (Spearman) | FAIL in the previous run (45.37 vs 47.96) | | 47.96 |

`token_agree` is a word-level match of 64 greedy tokens against the HF continuation of
6 prompts of `prompt_tokens` tokens (6144 gemma2, 2048 gemma3). One different token
makes the rest diverge, so it is coarse (each document is worth about 17 points).

Out of scope here, but seen in the same run: `float16` on the GPU gives exactly 0.0 for
`gemma3`, `gemma3_long` and `pegasus` (probably float16 overflow, see `problems.json`).

## Problem 1: gpt2 int8 (root cause found)

The damage comes from quantizing the **activations of the output projection** (`lm_head`,
tied to the token embedding `wte`).

Mean per-token NLL on 12 SQuAD-style prompts (`investigations/gpt2-int8/`):

| Setup | NLL |
|---|---|
| HF float32 | 2.8379 |
| CT2 float32 | 2.8379 |
| CT2 int8 weights loaded as float32 (weight quantization only) | 2.9054 |
| CT2 int8 / int8_float32 compute | 3.6790 |

Simulating CT2's scheme in HF (per-row int8 weights, per-token dynamic int8 activations),
one module family at a time: qkv 2.8371, attention proj 2.8377, mlp fc 2.8374, mlp proj
2.8441, **lm_head 3.6747**. Everything quantized except lm_head: **2.8315**. The simulation
reproduces CT2's 3.679, and weights alone cost little (2.9030) while activations alone give
3.6102.

Why: the final hidden state (the input of `lm_head`) has huge outlier channels: max |x|
301.7 against a median of 0.335 (ratio about 900), mostly in channels 496, 430 and 36. The
per-token int8 scale is set by the outlier and the remaining channels are crushed.

## Hypotheses not tested yet

1. **Tied embeddings.** qwen2, qwen3 and gemma tie the output projection to the embedding
   like GPT-2 and lose 3-7% under int8 on CPU, while untied TinyLlama loses 0.4%. This is
   consistent with Problem 1 but it is only a correlation.
2. **Not the whole story.** On the GPU, llama (untied) fails with int8_float16 (66.48 vs
   72.80) while it passes on CPU, and whisper, pegasus and gemma3 only fail on the GPU. The
   GPU int8_float16 path may have its own problem (different quantization of activations
   or float16 overflow in the dequantized result).
3. **Long prompts.** The collapse of gemma2_long and gemma3_long under int8 may be the same
   cause or an error that accumulates with sequence length. Not separated.
4. **wav2vec2bert and distilbert** (no tied output projection) fail for a different
   reason and have not been looked at.

## Next steps

1. Repeat `investigations/gpt2-int8/sim.py` with qwen2 and qwen3 (and one untied model as a
   control) to check whether `lm_head` activations are the cause there too (about 10 minutes
   each).
2. Find where CTranslate2 quantizes the output projection and how to leave its activations
   in float in the int8 modes (candidates: `python/ctranslate2/specs/model_spec.py`
   `_quantize`, and the int8 gemm path in `src/ops/gemm.cc` and `src/layers/`). Decide
   whether to skip only the activation quantization or the whole projection.
3. Apply the change, then rerun gpt2, qwen2, qwen3, gemma2/3 and the `*_long` entries on
   CPU and GPU with `python run.py --only gpt2,qwen2,qwen3,gemma3,gemma2_long,gemma3_long
   --quant int8` (CPU) and `--device cuda --hf-device cpu --quant int8_float16` (GPU).
4. For the GPU-only failures (llama, gemma3, whisper, pegasus int8_float16), run
   `diagnose.py` to separate conversion from inference, as done for gptneox.
5. Add the cases that remain failing to `problems.json` with their tolerance and cause.
6. Consider a per-model tolerance for the int8 entries if some loss is accepted as
   expected, and make `t5gemma_it` a meaningful case (it scores 0.0 vs 0.0, so it checks
   nothing).
