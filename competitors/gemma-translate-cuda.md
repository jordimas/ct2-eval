## Gemma benchmark (translate)

Intel(R) Xeon(R) CPU @ 2.30GHz (16 cores), GPU: Tesla T4
{"transformers": "5.20.2", "torch": "2.8.0", "llama.cpp": "version: 1.1.1-dev (build 1, commit 2ed8d09)", "ctranslate2": "4.9.3"}

### cuda / int8

| model | engine | compute | threads | tokens/s | avg tokens | avg time s | std s | BLEU | RSS MB | RSS std MB |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gemma-3-1b-it | CTranslate2 | int8 | 2 | 83.3 | 41.4 | 24.82 | 1.50 | 🟦 7.8 | 7142 | 14 |
| gemma-3-1b-it | llama.cpp | int8 | 2 | 🟩 109.4 | 40.7 | 🟩 18.58 | 0.14 | 7.6 | 1270 | 1 |

### cuda / float

| model | engine | compute | threads | tokens/s | avg tokens | avg time s | std s | BLEU | RSS MB | RSS std MB |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gemma-3-1b-it | HF transformers | fp16 | 2 | 13.7 | 41.7 | 152.67 | 14.28 | 7.6 | 3055 | 50 |
| gemma-3-1b-it | CTranslate2 | fp16 | 2 | 🟩 79.7 | 40.7 | 🟩 25.52 | 0.28 | 🟦 7.7 | 5927 | 6 |
| gemma-3-1b-it | llama.cpp | fp16 | 2 | 75.4 | 42.0 | 27.84 | 0.08 | 7.6 | 2164 | 1 |
