"""CTranslate2 full end-to-end test. See plan.md.

Parent mode: spawns one fresh child process per (model, quantization).
Child mode (--child name:quant): convert, run, score, print a JSON line.
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import refs
from models import DEFAULT_QUANT, MODELS, TOLERANCE
from tasks import METRICS, SEED, TASKS

HERE = Path(__file__).resolve().parent
# logs and converted models; set E2E_WORK to test another CT2 build from scratch
WORK = Path(os.environ.get("E2E_WORK") or HERE / "run")
RESULTS = HERE / "results"
BASELINES = HERE / "baselines.json"


def detect_platform(device):
    """ROCM | CUDA | cpu_intel | cpu_arm (MPS only via --platform: CT2 itself runs on CPU there)."""
    import platform, shutil
    if device == "mps":
        return "MPS"
    if device == "cuda":
        rocm = shutil.which("rocminfo") and not shutil.which("nvidia-smi")
        return "ROCM" if rocm else "CUDA"
    return "cpu_arm" if platform.machine().lower() in ("arm64", "aarch64") else "cpu_intel"


def key(name, quant, device):
    return f"{name}/{quant}/{device}"


def passes(higher, score, ref, tol):
    return score >= ref * (1 - tol) if higher else score <= ref * (1 + tol)


def child(args):
    try:
        import torch  # noqa: F401  must precede ctranslate2 on ROCm
    except ImportError:
        pass
    import random
    import numpy as np
    random.seed(SEED); np.random.seed(SEED)
    name, quant = args.child.split(":")
    cfg, task = MODELS[name], TASKS[MODELS[name]["task"]]
    scorer, higher = METRICS[cfg["metric"]]
    n = args.n or (8 if args.quick else args.num_samples)
    data = task["load"](cfg, n)

    # 1. convert
    out_dir = WORK / f"{cfg.get('convert_as', name)}-{quant}"  # *_long entries reuse the base model conversion
    t0 = time.time()
    if not (out_dir / "model.bin").exists():
        src = cfg["hf"]
        if cfg["task"] == "vad":
            from tasks import vad_model_file
            src = str(vad_model_file(cfg, "model_url"))
        if cfg.get("local_snapshot"):  # converter needs a local checkpoint dir (e.g. Drama 3)
            from huggingface_hub import snapshot_download
            snap = Path(snapshot_download(src))
            # the Drama 3 converter rejects symlinks (HF cache layout): hard-link real files
            src_dir = WORK / ("src-" + name)
            src_dir.mkdir(exist_ok=True)
            for f in snap.iterdir():
                dst = src_dir / f.name
                if not dst.exists():
                    try:
                        os.link(f.resolve(), dst)
                    except OSError:
                        shutil.copy2(f.resolve(), dst)
            src = str(src_dir)
        subprocess.run([str(Path(sys.executable).parent / cfg.get("converter", "ct2-transformers-converter")),
                        "--model", src,
                        "--output_dir", str(out_dir), "--quantization", quant,
                        "--force"], check=True, stdout=subprocess.DEVNULL)
    convert_s = time.time() - t0
    # 2. HF reference: from hf_baselines.json, computed only if not there
    hf_dev = args.hf_device or args.device
    ref = refs.get(name, cfg, hf_dev, n, data)
    failed = WORK / f"hfref-{name}-{hf_dev}-{n}.failed"  # written by hf_baseline.py
    if args.wait_ref and cfg["task"] != "tts":
        for _ in range(720):  # up to 1 h
            if ref or failed.exists():
                break
            time.sleep(5)
            ref = refs.get(name, cfg, hf_dev, n, data)
        if not ref and failed.exists():
            raise SystemExit(f"HF reference failed: {failed.read_text()}")
    if ref:
        ref_score, hf_out = ref["score"], ref.get("outputs")
    else:
        hf_out = task["hf"](cfg, data, hf_dev)
        ref_score = scorer(hf_out, data, hf_out)
        if cfg["task"] != "tts":  # TTS has no HF model, its reference is the input text
            refs.put(name, cfg, hf_dev, n, ref_score, hf_out, data=data)

    # Load CT2 after reference generation so both models do not occupy memory
    # together when the HF reference is missing.
    go = task["ct2"](str(out_dir), cfg, data, args.device, args.threads)
    print("CONVERT " + json.dumps(dict(convert_s=convert_s)), flush=True)

    # 3. CT2 run: warm-up, then timed runs
    outs = go()
    times = []
    for _ in range(args.runs):
        t = time.time(); outs = go(); times.append(time.time() - t)
    score = scorer(outs, data, hf_out)
    mismatch = None
    if cfg["task"] == "asr" and isinstance(hf_out, list) and len(hf_out) == len(outs):
        # % of utterances whose transcript differs from the HF one: much more
        # sensitive to numerical bugs than WER, which can hide logit errors
        mismatch = 100 * sum(a != b for a, b in zip(outs, hf_out)) / len(outs)
    print("RESULT " + json.dumps(dict(
        model=name, quant=quant, device=args.device, metric=cfg["metric"],
        score=score, ref=ref_score, higher=higher, n=n,
        items_per_s=len(data[next(iter(data))]) / statistics.median(times),
        convert_s=convert_s, mismatch=mismatch)))


def flush_results(rows, args):
    """Merge rows into results/ct2_<version>_<PLATFORM>.json and re-render the HTML."""
    import ctranslate2
    plat = args.platform or detect_platform(args.device)
    out = RESULTS / f"ct2_{ctranslate2.__version__}_{plat}.json"
    computed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in rows:
        r.setdefault("computed_at", computed_at)
    rows = [dict(r, device=args.device) for r in rows]
    # fresh by default: the report holds only this run's cases; --merge keeps rows of earlier runs
    old = json.loads(out.read_text()) if args.merge and out.exists() else []
    k = lambda r: (r["model"], r["quant"], r["device"])
    new = {k(r) for r in rows}
    out.write_text(json.dumps([r for r in old if k(r) not in new] + rows, indent=2))
    metadata_path = out.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text()) if args.merge and metadata_path.exists() else {}
    metadata["skipped"] = metadata.get("skipped", []) + getattr(args, "skipped", [])
    metadata_path.write_text(json.dumps(metadata, indent=2))
    from report import render
    return out, render(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--only", default="", help="comma-separated model names")
    ap.add_argument("--quant", default="", help="comma-separated, overrides defaults")
    ap.add_argument("--include-big", action="store_true", help="7B-class models")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--merge", action="store_true",
                    help="keep rows from earlier runs in the report (default: only this run's cases)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--update-baselines", action="store_true")
    ap.add_argument("--platform", choices=["ROCM", "CUDA", "cpu_intel", "cpu_arm", "MPS"],
                    help="label for the result file (default: auto-detected)")
    ap.add_argument("--hf-device", default="", choices=["", "cpu", "cuda", "mps"],
                    help="device for the HF reference (default: same as --device)")
    ap.add_argument("--wait-ref", action="store_true",
                    help="wait for hf_baseline.py (running in parallel) to produce the HF reference")
    ap.add_argument("--child")
    args = ap.parse_args()
    WORK.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)

    if args.list:
        for k, v in MODELS.items():
            print(f"{k:12} {v['task']:14} {v['hf']}")
        return
    if args.child:
        return child(args)

    names = [x for x in args.only.split(",") if x] or list(MODELS)
    quants = [q for q in args.quant.split(",") if q] or \
        (DEFAULT_QUANT[args.device])
    if args.quick:
        quants = quants[:1]
    baselines = json.loads(BASELINES.read_text()) if BASELINES.exists() else {}
    rows, failed = [], 0
    jobs = [(name, q) for name in names
            if not (MODELS[name].get("big") and not args.include_big and not args.only)
            if args.device in MODELS[name].get("devices", [args.device])
            for q in ([x for x in args.quant.split(",") if x] or MODELS[name].get("quants", {}).get(args.device) or quants)[:1 if args.quick else None]]
    selected = {name for name, _ in jobs}
    args.skipped = [
        dict(model=name, device=args.device, reason=(
            f"Unsupported device: {args.device}; supported: {', '.join(cfg['devices'])}"
            if args.device not in cfg.get("devices", [args.device])
            else "Excluded by --only" if args.only
            else "Big model excluded; enable with --include-big"))
        for name, cfg in MODELS.items() if name not in selected]
    t_start, done = time.time(), 0

    def progress():
        nonlocal done
        done += 1
        el = time.time() - t_start
        eta = el / done * (len(jobs) - done)
        print(f"  [progress] completed {done}/{len(jobs)}, left {len(jobs) - done}, "
              f"elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)

    for name, q in jobs:
        if True:
            cmd = [sys.executable, __file__, "--child", f"{name}:{q}",
                   "--device", args.device, "--threads", str(args.threads),
                   "--runs", str(args.runs), "--num-samples", str(args.num_samples)]
            if args.quick: cmd.append("--quick")
            if args.hf_device: cmd += ["--hf-device", args.hf_device]
            if args.wait_ref: cmd.append("--wait-ref")
            p = subprocess.run(cmd, capture_output=True, text=True)
            log = WORK / f"{name}_{q}_{args.device}.log"
            log.write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            converted = any(l.startswith("CONVERT ") for l in p.stdout.splitlines())
            if p.returncode or not line:
                rows.append(dict(model=name, quant=q, convert="ok" if converted else "FAIL",
                                 infer="FAIL", status="ERROR", err=p.stderr[-500:], log=log.name))
                print(f"{name}/{q}: ERROR (see {log})", flush=True)
                failed += 1
                flush_results(rows, args)
                progress()
                continue
            r = json.loads(line[7:])
            tol = TOLERANCE[q]
            max_score = MODELS[name].get("max_score")  # absolute ceiling (no HF reference, e.g. TTS)
            ok = (r["score"] <= max_score if max_score is not None
                  else passes(r["higher"], r["score"], r["ref"], tol))
            base = baselines.get(key(name, q, args.device))
            if base is not None:
                ok &= passes(r["higher"], r["score"], base, tol)
            if args.update_baselines:
                baselines[key(name, q, args.device)] = r["score"]
            max_mm = MODELS[name].get("max_mismatch")
            if max_mm is not None and not q.startswith("int8"):  # int8 noise flips characters: gate on WER only
                if r.get("mismatch") is None:
                    ok = False  # reference cached without transcripts: rerun hf_baseline.py --force
                else:
                    ok &= r["mismatch"] <= max_mm
            r["convert"] = r["infer"] = "ok"
            r["status"] = "PASS" if ok else "FAIL"
            r["log"] = log.name
            print(f"{name}/{q}: {r['status']} ({r['metric']}={r['score']:.4f}, ref={r['ref']:.4f}"
                  + (f", transcripts differing from HF={r['mismatch']:.1f}%" if r.get("mismatch") is not None else "") + ")", flush=True)
            failed += not ok
            rows.append(r)
            flush_results(rows, args)
            progress()

    if args.update_baselines:
        BASELINES.write_text(json.dumps(baselines, indent=2, sort_keys=True))
    out, page = flush_results(rows, args)
    print(f"\n{failed} failed; results: {out} and {page}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
