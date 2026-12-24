"""Compute the HuggingFace reference score for each model (no CTranslate2).

Stores them in hf_baselines.json, which run.py reads. Only missing entries are
computed, so after one run per device/sample count run.py only needs to
convert and run CT2.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import refs
from models import MODELS
from tasks import METRICS, SEED, TASKS

HERE = Path(__file__).resolve().parent
WORK = HERE / "run"  # logs, converted models, HF reference cache

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
ap.add_argument("--only", default="", help="comma-separated model names")
ap.add_argument("--include-big", action="store_true")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--num-samples", type=int, default=100)
ap.add_argument("--force", action="store_true", help="recompute stored references")
args = ap.parse_args()

n = 8 if args.quick else args.num_samples
WORK.mkdir(exist_ok=True)

names = [x for x in args.only.split(",") if x] or list(MODELS)
for name in names:
    cfg = MODELS[name]
    if cfg.get("big") and not args.include_big and not args.only:
        continue
    if cfg["task"] == "tts":
        continue  # no HF model to compare with
    failed = WORK / f"hfref-{name}-{args.device}-{n}.failed"
    failed.unlink(missing_ok=True)
    random.seed(SEED); np.random.seed(SEED)
    task, (scorer, _) = TASKS[cfg["task"]], METRICS[cfg["metric"]]
    try:
        data = task["load"](cfg, n)
        if not args.force and refs.get(name, cfg, args.device, n, data):
            print(f"{name}: already in {refs.FILE.name}")
            continue
        t = time.time()
        out = task["hf"](cfg, data, args.device)
        score = scorer(out, data, out)
    except Exception as e:
        print(f"{name}: FAILED {e!r}")
        failed.write_text(repr(e))  # unblocks run.py --wait-ref
        continue
    refs.put(name, cfg, args.device, n, score, out, time.time() - t, data)
    print(f"{name}: {cfg['metric']}={score:.3f}")
