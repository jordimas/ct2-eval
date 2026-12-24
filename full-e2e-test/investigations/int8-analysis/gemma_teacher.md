# Gemma same-continuation probe

ROCm gfx1151, CT2 4.9.3; `long_teacher_probe.py` loads the same float32-saved
weights and compares `float32` and `int8_float32`, quantizing the latter at
load. For each prompt it generates 32 greedy reference tokens and scores the
same reference continuation under both compute types. The short prompt keeps
the first token and the last 255 tokens of the long prompt. Inputs therefore
share a suffix but differ in context and are not a controlled test of length
alone. `score_batch` computes teacher-forced scores, while generation uses the
generation path; these results do not isolate prefill versus decoding.

Gemma3, three documents, 256 versus 2048 input tokens:

| Document | First different token, zero-based | Float logit margin over INT8's choice | Mean absolute reference-token log-probability difference |
|---|---|---|---|
| 0, 256 | no difference in 32 | — | 0.118 |
| 0, 2048 | 27 | 0.205 | 0.042 |
| 1, 256 | 6 | 0.050 | 0.098 |
| 1, 2048 | 2 | 0.027 | 0.105 |
| 2, 256 | 3 | 0.230 | 0.105 |
| 2, 2048 | 1 | 0.111 | 0.029 |

There is a real numeric change on the *same* continuations; it is not solely a
text matching artifact. The greedy divergence does not directly track its
average magnitude: document 2 diverges after one token at long length despite
having the smallest average log-probability error here. At the first changed
choice, the float model prefers its chosen token over INT8's token by 0.027–0.230
raw logit units; the first difference can be a close choice, though closeness
alone does not identify which layer caused the change. These three inputs do
not exclude a long-context-specific bug. More matched prompts are needed.

Gemma2, one document, 256 versus 6144 input tokens: first differing token
positions were 1 and 4 respectively, while mean absolute reference-token
log-probability differences were 0.079 and 0.079. At the first difference,
float logit margins over the INT8 choice were 0.201 and 0.097, respectively.
This one-document result does not identify the source of the perturbation or
establish how it scales.

Run from `full-e2e-test/`:

```
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/long_teacher_probe.py gemma3 3
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/long_teacher_probe.py gemma3 3 --no-score
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/long_teacher_probe.py gemma2 1
/home/jordi/sc/CTranslate2/build/amd/venv/bin/python investigations/int8-analysis/long_teacher_probe.py gemma2 1 --no-score
```
