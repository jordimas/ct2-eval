"""Tell conversion problems from inference problems for one model.

Converts the model once per saved-weights type, then scores it for several
(device, compute_type) combinations, plus the HF reference on the same data:

  - weights float32 on cpu/float32   -> baseline: is the conversion itself fine?
  - same weights on cuda/<compute>   -> does the GPU kernel/compute type break it?
  - float16 weights on cpu           -> are the float16-converted weights fine?

If cpu is good and cuda float16 is bad with the same weights, it is inference
(kernel/compute type), not conversion.

    python diagnose.py gptneox --n 30
"""
import sys
sys.path.insert(0, "/home/jordi/sc/ct2-eval/full-e2e-test")
import argparse
import subprocess
import sys
from pathlib import Path

import ctranslate2

import os
from models import MODELS
from tasks import METRICS, TASKS

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
WORK = HERE / "run"  # logs, converted models, HF reference cache

# (saved weights, device, compute_type at load time)
MATRIX = [
    ("float32", "cpu", "float32"),
    ("float32", "cuda", "float32"),
    ("float32", "cuda", "float16"),
    ("float32", "cuda", "int8_float16"),
    ("int8", "cpu", "int8"),
    ("int8", "cpu", "float32"),
    ("int8", "cuda", "float16"),
    ("int8", "cuda", "int8_float16"),
]

if os.environ.get("ONLY_CUDA"):
    MATRIX = [r for r in MATRIX if r[1] == "cuda"]
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()

cfg, task = MODELS[args.model], TASKS[MODELS[args.model]["task"]]
scorer, _ = METRICS[cfg["metric"]]
data = task["load"](cfg, args.n)


def force_compute_type(ct):
    """ctranslate2.<Cls>(...) calls in tasks.py pick up compute_type=ct."""
    for holder, names in ((ctranslate2, ["Translator", "Generator", "Encoder"]),
                          (ctranslate2.models, ["Whisper", "Wav2Vec2"])):
        for n in names:
            orig = getattr(holder, "_orig_" + n, None) or getattr(holder, n)
            setattr(holder, "_orig_" + n, orig)
            setattr(holder, n, lambda *a, _o=orig, **k: _o(*a, **{**k, "compute_type": ct}))


print(f"{args.model} ({cfg['metric']}), n={args.n}", flush=True)
hf_out = None if os.environ.get("ONLY_CUDA") else task["hf"](cfg, data, "cpu")
print(f"{'weights':8} {'device':6} {'compute':13} score", flush=True)
print(f"{'HF':8} {'cpu':6} {'float32':13} {scorer(hf_out, data, hf_out) if hf_out else float('nan'):.3f}  (reference)", flush=True)
for weights, device, compute in MATRIX:
    d = WORK / f"{args.model}-{weights}"
    if not d.exists():
        subprocess.run([str(Path(sys.executable).parent / "ct2-transformers-converter"),
                        "--model", cfg["hf"], "--output_dir", str(d),
                        "--quantization", weights, "--force"],
                       check=True, stdout=subprocess.DEVNULL)
    try:
        force_compute_type(compute)
        out = task["ct2"](str(d), cfg, data, device, args.threads)()
        res = f"{scorer(out, data, hf_out):.3f}"
    except Exception as e:
        res = f"ERROR {str(e)[:80]}"
    print(f"{weights:8} {device:6} {compute:13} {res}", flush=True)
