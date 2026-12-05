# T5Gemma benchmark

Encoder-decoder counterpart of the [whisper](../whisper) benchmark. Compares HF transformers and CTranslate2 on T5Gemma (`t5gemma-b-b-prefixlm-it`, `t5gemma-2b-2b-prefixlm-it`) translating English to Spanish (Mexico) with the first 100 segments of [WMT24++](https://huggingface.co/datasets/google/wmt24pp) (pinned revision). Reports BLEU (sacrebleu, 13a), average time over `--runs` runs with its standard deviation, and generated tokens/s. Default beam: 1 (greedy).

llama.cpp is not included: it has no T5Gemma architecture (only T5 and the T5 encoder).

## Setup

```sh
make install-ct2    # CTranslate2 4.9.2 (CT2_VERSION=x.y.z or CT2_WHEEL=path/to/file.whl)
make ct2-models     # convert the models to CTranslate2 (float16 weights); MODELS="t5gemma-b-b-prefixlm-it" to select
```

HF models are downloaded on first use.

## Run

```sh
uv run bench.py                  # every available device (cpu, cuda)
uv run bench.py --device cpu --compute int8
```

| device | HF transformers | CTranslate2 |
|---|---|---|
| cpu | fp32, int8 (torch dynamic quantization) | fp32, int8 |
| cuda | fp16 | fp16, int8 |

Options: `--backends hf,ct2` (`ct2@4.9.2` also checks the installed version), `--models`, `--beams`, `--segments`, `--max-len`, `--batch`, `--threads`, `--runs`.

Prompt: `Translate English to Spanish: <text>\nSpanish:`, generation stops at `<eos>`, `<end_of_turn>` or a newline. Results go to `results/` (`results.json`, `results.html`, one hypothesis file per run). `uv run python -I summary.py results/results.json` prints a markdown summary.
