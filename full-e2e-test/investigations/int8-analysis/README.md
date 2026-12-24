# INT8 quality investigation

These findings supplement `../../int8.md`. The saved results and earlier probes
use CT2 4.9.3; the new GPU tests use the ROCm 4.9.3 build on gfx1151. Scores
are sample-specific; small changes in greedy output can change task scores.

## GPT-2 and Qwen

The earlier GPT-2 ablation isolates activation quantization at the output head:
float NLL 2.838, head-only quantization 3.675, and all quantized except the head
2.832. The head input has a few very large channels; one per-token scale makes
the remaining values coarse. See `../gpt2-int8/`.

The same explanation does not generalize to the Qwen checkpoints tested. On
12 teacher-forced SQuAD prompts, Qwen2 NLL is 1.816 float, 1.811 with just the
head quantized, 1.911 with all linear layers quantized, and 1.906 with all but
the head quantized. Qwen3 gives 1.790, 1.792, 1.854 and 1.846 respectively.
MLP and attention projections contribute; the ablation does not establish which
causes the end-to-end F1 loss. The shared embedding is not sufficient to explain
the difference. Method and complete results: `../int8-sim/`.

## GPU mixed precision

Prior matched-weight experiments show lower scores with ROCm `int8_float16`
than CPU `int8` for Llama, Gemma3, Whisper and Pegasus, but that comparison
changes both device and non-INT8 precision. CPU/GPU float32 scores agree in
the earlier tests. See `../int8-gpu/` for the matrix and its small sample size.
Matching scores are evidence for those inputs and metrics, not proof that all
conversion and inference paths are correct. Nonempty output also does not rule
out partial float16 overflow.

A new same-device comparison with the same INT8-saved TinyLlama weights on
30 SQuAD examples gives F1 75.734 for `int8_float32` and 68.498 for
`int8_float16`. The non-INT8 compute precision matters in this experiment;
this comparison alone does not isolate a particular operation or prove an
INT8 GEMM defect. The same comparison for Gemma3 gives 90.853 versus 82.24;
the latter is from the prior controlled run on the same 30 examples and
saved weights. Pegasus ROUGE-L is 13.780 versus 10.03 under the same
conditions; its `int8_float16` value is also from the prior controlled run.
Whisper WER is 8.561% versus 10.747%, again with the same 30 examples and
INT8-saved weights; the float16 result is from the prior run.

## Long contexts

The suite's `token_agree` is actually difflib word-level sequence similarity,
averaged over at most six documents; it is not exact token agreement. Divergent
greedy continuations can amplify a small early logit change.

New ROCm probe: one Gemma3 document, same float32-saved weights, greedy 32-token
continuations, baseline GPU float32 versus GPU INT8 (weights quantized at load).
For input lengths 128, 512 and 2048, the first differing token was at zero-based
positions 10, 2 and 27 respectively, for both `int8_float32` and `int8_float16`.
Each shorter input used the beginning token and the end of the long input. This
single example shows that divergence can happen at short lengths and need not
grow monotonically with prompt length; the prompt content also changes, so it
cannot rule out a long-context-specific bug. Compare same-prefix logits across
multiple prompts and lengths to distinguish this from accumulated error.

For Gemma2, with the same procedure at input lengths 128, 512 and 6144, the
first differences were at positions 1, 21 and 4 for `int8_float32`, and 5, 21
and 3 for `int8_float16`. These are also single-prompt observations, not a
measurement of long-context accuracy.

## Speech and encoders

Wav2Vec2BERT's test checks exact transcript equality to HF. The requested 100
examples contain only 73 actual utterances: CPU float32 differs on 3, CPU INT8
on 8, and GPU INT8 on 6. CPU INT8 WER is 10.61%, equal to CPU float32; GPU
INT8 WER is 10.70%, equal to HF at reported precision. Thus the mismatch gate
fails, but these results do not demonstrate worse WER. Exact equality and WER
measure different things; examine paired edits on a larger dataset.

For DistilBERT on the cached 100 STS-B pairs, a new CPU control before the ROCm
verification request measured Spearman 47.960 with float weights/float compute,
47.781 with INT8-saved weights dequantized to float, and 45.793 with INT8
weights and INT8/float32 compute. Pooled embedding RMSE was 0.0061 and 0.0315
for the latter two comparisons. This implicates activation quantization or
integer compute more than weight quantization for this run. The earlier score
45.366 falls just below the 5% threshold of 45.562; this control is just above
it. The difference between runs is unexplained, so the boundary failure needs
repeatability checks and more examples.

## Next discriminating tests

1. Compare ROCm `int8_float32`, `int8_float16`, and dequantized float32 using
   the same weights and inputs. Inspect intermediate activations and nonfinite
   counts, then isolate affected layer families; the compute types differ in
   more than just the GEMM input dtype.
2. Compare CPU and ROCm quantizer outputs on identical finite inputs, then
   compare integer GEMM accumulators. This separates backend arithmetic from
   differences introduced by float16 elsewhere.
3. Use teacher-forced shared continuations, token margins and multiple prompt
   lengths for Gemma, alongside task-level greedy scores. Repeat across prompts.
4. Increase speech and STS-B samples, retain paired per-item outputs, and
   investigate DistilBERT run-to-run and thread/backend differences before
   changing tolerances.

## Reproduction

From `full-e2e-test/`, with existing converted models and cached datasets:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-long-probe.py gemma3
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2-long-probe.py gemma2
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/ct2_gpu_compare.py llama int8_float32
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python investigations/int8-analysis/ct2-distil-probe.py
```

The scripts are focused probes, not a complete benchmark. ROCm device access
may require running outside a restricted sandbox. The long probe uses the
float32-saved model and quantizes at load, whereas the GPU comparison uses the
INT8-saved model. Confirm the effective compute type and refresh converted
model directories when testing changed converter/runtime code.
