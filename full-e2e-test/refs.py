"""HF reference baselines, kept in hf_baselines.json (tracked in git).

An entry is reused until it is missing or was computed for a different
checkpoint, task, metric or input data; `hf_baseline.py --force` recomputes it
anyway. Each entry records the Transformers version that produced it (a new
version alone does not recompute it).
"""
import hashlib
import json
import os
from pathlib import Path

FILE = Path(__file__).resolve().parent / "hf_baselines.json"
NEEDS_OUTPUTS = ("asr", "lm_long", "vad")  # comparisons require reference outputs


def _read():
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def fingerprint(data):
    """Hash of the task inputs, exactly as both HF and CT2 receive them."""
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(key.encode())
        for x in data[key]:
            h.update(x.tobytes() if hasattr(x, "tobytes") else json.dumps(x).encode())
    return h.hexdigest()[:16]


def get(name, cfg, device, n, data=None):
    """The stored entry, or None if it has to be computed."""
    e = _read().get(f"{name}/{device}/{n}")
    if not e or e["hf"] != cfg["hf"] or e["metric"] != cfg["metric"]:
        return None
    # entries imported from older caches have no task/data hash to compare
    if e.get("task", cfg["task"]) != cfg["task"]:
        return None
    if data is not None and "data" in e and e["data"] != fingerprint(data):
        return None
    if cfg["task"] in NEEDS_OUTPUTS and "outputs" not in e:
        return None
    return e


def put(name, cfg, device, n, score, outputs, seconds=None, data=None):
    entry = dict(hf=cfg["hf"], metric=cfg["metric"], score=score)
    if data is not None:  # computed now, so the provenance is known
        import transformers
        entry.update(task=cfg["task"], data=fingerprint(data),
                     transformers=transformers.__version__)
    if cfg["task"] == "vad" or (
            isinstance(outputs, list) and all(isinstance(x, str) for x in outputs)):
        entry["outputs"] = outputs
    if seconds is not None:
        entry["seconds"] = seconds
    store = _read()  # re-read: another process may have added entries
    store[f"{name}/{device}/{n}"] = entry
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, FILE)
