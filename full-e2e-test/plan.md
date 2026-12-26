# full-e2e-test

End-to-end test of CTranslate2: **convert -> load -> run -> score**, for every
model family the converters support, with a quality metric per task.

## Plan

1. **Registry** (`models.json`): the single list of supported models: small
   public checkpoint, task and the metric to use (`bleu`, `chrf`, `rougeL`,
   `wer`, `squad_f1`, `spearman`), plus per-quantization tolerances. `models.py` loads it.
2. **Pipeline** (`run.py`), per model x quantization, each in a fresh process.
   Conversion and inference are tested and reported as separate stages
   (`convert`: converter succeeds and CT2 loads the model; `infer`: runs and scores):
   1. convert with `ct2-transformers-converter --quantization <q>`
   2. run the task on a pinned, fixed-size dataset slice (fixed seed, beam/greedy)
   3. score it (`tasks.py`)
   4. compare against the **HF reference** score (same inputs, same decoding),
      and against `baselines.json` (absolute floor)
3. **Quality metrics**

   | Task | Families | Metric |
   |---|---|---|
   | translation | Marian/OPUS-MT, NLLB, M2M100, mBART, T5 | BLEU + chrF (sacrebleu) |
   | summarization | BART, Pegasus | ROUGE-L |
   | asr | Whisper, Wav2Vec2 | WER (jiwer) |
   | lm (decoder-only) | GPT-2, Llama, Mistral, Qwen2, Qwen3, Gemma 2/3/4 | few-shot extractive QA on SQuAD, F1 (greedy `generate_batch`) |
   | lm translation (decoder-only) | Gemma 4, Qwen3.8 | FLORES eng->cat as a 2-shot completion, BLEU (greedy) |
   | tts (Drama 3) | Drama 3 (`fishaudio/drama-3`, 41 GB, `big`) | FLORES English sentences synthesized by `ctranslate2.models.Drama3`, transcribed by whisper-tiny, round-trip WER. No HF implementation exists, so the reference is the ground-truth text and the pass criterion is the absolute `max_score` ceiling in `models.json` (15 WER) instead of the relative tolerance. Needs a local checkpoint (`local_snapshot`) and per-model `quants` (float32, int8_float32 on CPU). |
   | tts (OmniVoice) | OmniVoice (`k2-fsa/OmniVoice`, `big`, needs CT2 4.9.5+) | same round-trip WER as Drama 3; clip duration estimated at 2.5 words per second |
   | encoder | BERT, DistilBERT, XLM-R | semantic similarity on STS-B, Spearman of cosine(mean-pooled embeddings) vs gold |

4. **Pass criteria**: CT2 score must not be worse than the HF reference by more
   than the per-quantization tolerance (`TOLERANCE`), and must beat the floor
   in `baselines.json` (if present). Exit code is non-zero on any failure.
5. **Report**: `results/ct2_<version>_<PLATFORM>.json` (PLATFORM = ROCM, CUDA, cpu_intel, cpu_arm or MPS; auto-detected, override with `--platform`) and `ct2_<version>_<PLATFORM>.html`, rendered from that JSON by `report.py` using `template.html` (re-render any time: `python report.py results/ct2_X.json`).
6. **Benchmarking hygiene** (from `AGENT.md`): pinned seeds/datasets, warm-up,
   fixed threads (`--threads 2`), sequential runs, fresh process per case.
   Throughput (median over `--runs`) is recorded but is *not* a pass criterion.

Silero VAD uses the official v6 safetensors conversion and ONNX reference at a
pinned Git revision. It runs on CPU in float32; GPU reports record the unsupported
device as a skip. Its inputs include LibriSpeech audio, silence, a partial chunk,
and a stream longer than 512 chunks. The maximum absolute probability difference
from ONNX must be at most `1e-5`, including across repeated inference calls.

Out of scope for now: AWQ/GPTQ checkpoints, multi-GPU, and model families
needing custom converters (Gemma3/4, T5Gemma, Parakeet - see `../samples`).
Add them as registry entries once their converter paths are stable.

## Usage

Install PyTorch for your platform first, then the pinned harness dependencies,
then the CTranslate2 wheel under test (it is not in `requirements.txt`, so the
harness never silently tests a different build):

    uv venv .venv
    uv pip install --python .venv/bin/python torch            # or the CUDA/ROCm index for your platform
    uv pip install --python .venv/bin/python -r requirements.txt
    uv pip install --python .venv/bin/python path/to/ctranslate2-*.whl
    source .venv/bin/activate

`requirements.txt` pins everything the harness imports to the versions the full
run was validated with: Transformers 5.x (needed by T5Gemma 2 and Gemma 4) and a
`datasets` release new enough to read the cached dataset schemas. Validated with
torch 2.15.0+cpu and 2.12.0+rocm7.2. Per-case stdout and stderr are saved under
`results/`, including conversion failures; the JSON report links each case to its
log filename.

    uv pip install -r requirements.txt
    python run.py --list
    python run.py --quick                       # tiny subset, 1 quantization
    python run.py --only marian,whisper --device cpu
    python run.py --device cuda --update-baselines

## HF baseline

    python hf_baseline.py --device cpu          # all models
    python hf_baseline.py --only marian,whisper --quick

Computes the HuggingFace reference score per model (same data, same decoding,
no CTranslate2). It stores score and output text in
`hf_baselines.json`, which `run.py` reads and which is tracked in git, with the
Transformers version, task and a hash of the input data. A
reference is computed only if missing (or its checkpoint or metric changed);
use `--force` after changing data, prompts or decoding. Use the same
`--device` and `--num-samples`/`--quick` as the `run.py` invocation.

## Directories

- `results/`: only `ct2_<version>_<PLATFORM>.json` and `.html`.
- `run/`: everything else produced while running (per-case logs, converted models, HF reference cache, pid files). Git-ignored.

## Problems

`problems.json` lists issues found while running the suite (open, fixed with commit, notes); `python report.py --problems` renders `problems.html` from it.

## Parallel run (CT2 on GPU, HF reference on CPU)

    python hf_baseline.py --device cpu &
    python run.py --device cuda --hf-device cpu --wait-ref

`--wait-ref` makes `run.py` poll for each model's reference while
`hf_baseline.py` produces it. A failed reference is recorded as an error, so
`run.py` fails that case instead of waiting. The ROCm wheel is the
`rocm-python-wheels-Linux.zip` asset of the CTranslate2 release (here v4.9.2).
`MPS` has no CT2 backend: use `--platform MPS --hf-device mps` to label a run
whose HF reference ran on MPS (CT2 itself runs on CPU).
