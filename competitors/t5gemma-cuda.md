## T5Gemma benchmark

Intel(R) Xeon(R) CPU @ 2.30GHz (16 cores), GPU: Tesla T4
{"transformers": "5.20.2", "torch": "2.8.0", "sacrebleu": "2.6.0", "ctranslate2": "4.9.3"}

### cuda / int8

| model | beam | engine | compute | threads | BLEU | avg time s | std s | tokens/s | avg tokens | RSS MB | RSS std MB |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| t5gemma-b-b-prefixlm-it | 1 | CTranslate2 | int8 | 2 | 18.99 | 7.17 | 0.26 | 196.7 | 70.5 | 3373 | 0 |
| t5gemma-2b-2b-prefixlm-it | 1 | CTranslate2 | int8 | 2 | 44.53 | 35.98 | 0.08 | 43.6 | 78.5 | 4066 | 0 |

### cuda / float

| model | beam | engine | compute | threads | BLEU | avg time s | std s | tokens/s | avg tokens | RSS MB | RSS std MB |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| t5gemma-b-b-prefixlm-it | 1 | HF transformers | fp16 | 2 | 14.36 | 62.19 | 0.37 | 35.9 | 111.5 | 1985 | 0 |
| t5gemma-b-b-prefixlm-it | 1 | CTranslate2 | fp16 | 2 | 🟦 14.47 | 🟩 10.74 | 0.21 | 🟩 215.7 | 115.9 | 4404 | 7 |
| t5gemma-2b-2b-prefixlm-it | 1 | HF transformers | fp16 | 2 | 🟦 44.51 | 119.24 | 1.75 | 13.6 | 81.0 | 3889 | 20 |
| t5gemma-2b-2b-prefixlm-it | 1 | CTranslate2 | fp16 | 2 | 44.06 | 🟩 47.85 | 0.10 | 🟩 32.9 | 78.8 | 3385 | 0 |
