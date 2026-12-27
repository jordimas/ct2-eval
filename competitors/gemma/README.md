# Gemma benchmark

Decoder-only counterpart of the [t5gemma](../t5gemma) benchmark, mirroring the `gemma_generation` task of the CTranslate2 release gate. Compares llama.cpp, HF transformers and CTranslate2 on `gemma-3-270m` ([unsloth mirror](https://huggingface.co/unsloth/gemma-3-270m)) and `gemma-3-1b-it` ([jordimas/gemma-3-1b-it](https://huggingface.co/jordimas/gemma-3-1b-it)), both at pinned revisions, no Hugging Face token needed, greedy generation of up to 64 tokens for 20 SQuAD validation prompts (`Context: ... Question: ... Answer:`, shuffled with seed 42, context cut to 400 tokens). Reports generated tokens/s, average time over `--runs` runs with its standard deviation, and SQuAD token F1 of the first line of the answer (a sanity check that every engine generates the same thing; a base 270M model scores low in absolute terms).

## Setup

`make` alone only lists the targets.

```sh
make build-llama-cpp     # clone llama.cpp (pinned tag) and build llama-completion (GPU backend auto-detected)
make llama-cpp-models    # convert the model to GGUF (f16) and quantize it to q8_0 (int8)
make install-ct2         # CTranslate2 4.9.3 (CT2_VERSION=x.y.z or CT2_WHEEL=path/to/file.whl)
make ct2-models          # convert the model to CTranslate2 (float32 weights)
```

`BACKEND=cpu|cuda|hip|vulkan` overrides the llama.cpp GPU backend. HF models are downloaded on first use.

## Optional single-thread CPU comparison

On Linux x86-64 with AVX2 and FMA, CI also compares [tiny-gemma](https://github.com/fattorib/tiny-gemma) with CTranslate2 4.9.5 on one thread. Both use the same pinned checkpoints and Hugging Face tokenizer. The C++ adapter calls tiny-gemma’s INT8 weight-only kernels and times prefill and greedy decoding, excluding model loading and tokenization. The reports compare winners within each thread count. When counts vary, use the per-row `threads` field in JSON.

```sh
make build-tiny-gemma tiny-gemma-models
uv run bench.py --device cpu --compute int8 --threads 1 --backends tiny-gemma,ct2
uv run bench.py --device cpu --compute int8 --threads 1 --backends tiny-gemma,ct2 --task translate --models gemma-3-1b-it
```

## Run

```sh
uv run bench.py                  # every available device (cpu, cuda)
uv run bench.py --device cpu --compute int8
```

| device | llama.cpp | HF transformers | CTranslate2 |
|---|---|---|---|
| cpu | fp16 weights, int8 (q8_0) | fp32, int8 (torch dynamic quantization) | fp32, int8 |
| cuda | fp16, int8 (q8_0) | fp16 | fp16, int8 |

Second task, `--task translate`: long generations (up to 256 tokens) translating English to Spanish (Mexico) with the first `--prompts` (default 50) WMT24++ segments, as in the [t5gemma](../t5gemma) benchmark, scored with BLEU (sacrebleu, 13a) and stopped at `<eos>`, `<end_of_turn>` or a newline. Results go to `results/translate/`. Use an instruction-tuned model (`--models gemma-3-1b-it`); the 270M base model cannot translate.

Options: `--task squad|translate`, `--backends cpp,hf,ct2` (`ct2@4.9.3` also checks the installed version), `--prompts`, `--max-new`, `--threads`, `--runs`.

Throughput counts generated tokens only, and llama.cpp time is `prompt eval + eval` as reported by `llama-completion` (model load excluded). Results go to `results/` (`results.json`, `results.html`, one generation file per engine). `uv run python -I summary.py results/results.json` prints a markdown summary.
