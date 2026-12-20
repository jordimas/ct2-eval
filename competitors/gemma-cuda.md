## Gemma benchmark (squad)

Intel(R) Xeon(R) CPU @ 2.30GHz (16 cores), GPU: Tesla T4
{"transformers": "5.20.2", "torch": "2.8.0", "llama.cpp": "version: 1.1.1-dev (build 1, commit 2ed8d09)", "ctranslate2": "4.9.3"}

### cuda / int8

| model | engine | compute | threads | tokens/s | avg tokens | avg time s | std s | F1 | RSS MB | RSS std MB |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gemma-3-270m | CTranslate2 | int8 | 2 | 163.2 | 52.7 | 6.46 | 0.43 | 24.7 | 3594 | 6 |
| gemma-3-270m | llama.cpp | int8 | 2 | 🟩 285.2 | 58.2 | 🟩 4.09 | 0.03 | 🟦 27.4 | 527 | 0 |
| gemma-3-1b-it | CTranslate2 | int8 | 2 | 68.4 | 16.6 | 4.85 | 0.36 | 🟦 64.9 | 4683 | 2 |
| gemma-3-1b-it | llama.cpp | int8 | 2 | 🟩 94.0 | 21.4 | 🟩 4.56 | 0.07 | 54.5 | 1269 | 1 |

### cuda / float

| model | engine | compute | threads | tokens/s | avg tokens | avg time s | std s | F1 | RSS MB | RSS std MB |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| gemma-3-270m | HF transformers | fp16 | 2 | 24.3 | 64.0 | 52.77 | 3.99 | 0.0 | 1837 | 0 |
| gemma-3-270m | CTranslate2 | fp16 | 2 | 🟩 177.6 | 64.0 | 7.21 | 0.71 | 0.0 | 3566 | 0 |
| gemma-3-270m | llama.cpp | fp16 | 2 | 167.8 | 52.6 | 🟩 6.27 | 0.05 | 🟦 25.3 | 766 | 0 |
| gemma-3-1b-it | HF transformers | fp16 | 2 | 13.5 | 64.0 | 94.79 | 9.43 | 55.1 | 3271 | 33 |
| gemma-3-1b-it | CTranslate2 | fp16 | 2 | 🟩 72.0 | 16.8 | 🟩 4.65 | 0.03 | 🟦 57.4 | 3578 | 3 |
| gemma-3-1b-it | llama.cpp | fp16 | 2 | 61.3 | 17.2 | 5.63 | 0.03 | 55.1 | 2163 | 1 |
