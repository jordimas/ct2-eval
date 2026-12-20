## Whisper benchmark

Intel(R) Xeon(R) CPU @ 2.30GHz (16 cores, 59 GB), GPU: Tesla T4
{"python": "3.10.22", "whisper.cpp": "v1.9.5", "transformers": "5.20.2", "torch": "2.8.0", "ctranslate2": ["4.9.3"], "onnxruntime-gpu": "1.23.2", "optimum-onnx": "0.1.0", "ort_transformers": "4.55.4"}

### cuda / float / beam 5

| model | beam | engine | compute | threads | WER % | avg time s | std s | RTF | RSS MB | RSS std MB |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| medium | 5 | HF transformers | fp16 | 2 | 🟦 4.08 | 19.96 | 0.60 | 0.169 | 2238 | 1 |
| medium | 5 | CTranslate2 | fp16 | 2 | 🟦 4.08 | 🟩 5.63 | 0.02 | 🟩 0.048 | 2290 | 0 |
| medium | 5 | whisper.cpp | fp16 | 2 | 4.76 | 9.52 | 1.48 | 0.081 | 377 | 44 |
| medium | 5 | ONNX Runtime | fp16 | 2 | 🟦 4.08 | 8.81 | 0.25 | 0.075 | 2284 | 3 |
| large-v3 | 5 | HF transformers | fp16 | 2 | 4.76 | 29.05 | 0.12 | 0.246 | 2256 | 0 |
| large-v3 | 5 | CTranslate2 | fp16 | 2 | 4.76 | 🟩 9.45 | 0.02 | 🟩 0.080 | 2298 | 3 |
| large-v3 | 5 | whisper.cpp | fp16 | 2 | 🟦 4.42 | 11.59 | 0.03 | 0.098 | 362 | 2 |
| large-v3 | 5 | ONNX Runtime | fp16 | 2 | 4.76 | 13.37 | 0.10 | 0.113 | 3984 | 0 |

**Winner**

- **Beam 5** (mean over medium, large-v3)
  - 🟩 Fastest, mean RTF: CTranslate2 (0.064)
  - 🟦 Most accurate, mean WER %: HF transformers (4.42), CTranslate2 (4.42), ONNX Runtime (4.42)


### cuda / int8 / beam 5

| model | beam | engine | compute | threads | WER % | avg time s | std s | RTF | RSS MB | RSS std MB |
|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|
| medium | 5 | CTranslate2 | int8 | 2 | 4.76 | 🟩 5.71 | 0.35 | 🟩 0.048 | 3517 | 0 |
| medium | 5 | whisper.cpp | int8 | 2 | 🟦 4.42 | 8.34 | 0.01 | 0.071 | 346 | 1 |
| large-v3 | 5 | CTranslate2 | int8 | 2 | 5.44 | 🟩 9.48 | 0.14 | 🟩 0.080 | 5002 | 0 |
| large-v3 | 5 | whisper.cpp | int8 | 2 | 🟦 4.76 | 11.02 | 0.02 | 0.093 | 351 | 1 |

**Winner**

- **Beam 5** (mean over medium, large-v3)
  - 🟩 Fastest, mean RTF: CTranslate2 (0.064)
  - 🟦 Most accurate, mean WER %: whisper.cpp (4.59)
