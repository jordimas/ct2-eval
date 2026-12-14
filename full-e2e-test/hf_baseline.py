"""Compute the HuggingFace reference score for each model (no CTranslate2).

Writes run/hfref-<model>-<device>-<n>.json (the cache run.py reads) and a
summary hf_baselines.json. Run once per device/sample count, then run.py
only needs to convert and run CT2.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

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
ap.add_argument("--force", action="store_true", help="recompute cached refs")
args = ap.parse_args()

n = 8 if args.quick else args.num_samples
WORK.mkdir(exist_ok=True)
summary_file = HERE / "hf_baselines.json"
summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}

names = [x for x in args.only.split(",") if x] or list(MODELS)
for name in names:
    cfg = MODELS[name]
    if cfg.get("big") and not args.include_big and not args.only:
        continue
    cache = WORK / f"hfref-{name}-{args.device}-{n}.json"
    if cache.exists() and not args.force:
        print(f"{name}: cached")
        continue
    random.seed(SEED); np.random.seed(SEED)
    task, (scorer, _) = TASKS[cfg["task"]], METRICS[cfg["metric"]]
    try:
        data = task["load"](cfg, n)
        t = time.time()
        out = task["hf"](cfg, data, args.device)
        score = scorer(out, data, out)
    except Exception as e:
        print(f"{name}: FAILED {e!r}")
        cache.write_text(json.dumps({"error": repr(e)}))  # unblocks run.py --wait-ref
        continue
    payload = {"score": score}
    if isinstance(out, list) and all(isinstance(x, str) for x in out):
        payload["outputs"] = out  # transcripts, for run.py's mismatch check
    cache.write_text(json.dumps(payload))
    summary[f"{name}/{args.device}/{n}"] = dict(
        hf=cfg["hf"], metric=cfg["metric"], score=score, seconds=time.time() - t)
    print(f"{name}: {cfg['metric']}={score:.3f}")

summary_file.write_text(json.dumps(summary, indent=2, sort_keys=True))
