"""Silero VAD v6: CTranslate2 SileroVAD vs faster-whisper's onnxruntime SileroVADModel (the drop-in it replaces)."""
import argparse, io, json, platform, statistics, tarfile, time, urllib.request
from importlib.metadata import version
from pathlib import Path
import numpy as np
import psutil
import soundfile as sf

HERE = Path(__file__).parent
RESULTS = HERE / "results"


FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/"


def clips(minutes):
    """Distinct FLEURS en_us test utterances (16 kHz mono float32, multiples of 512 samples) totalling <= `minutes`. Cached in data/en_us."""
    # tar + tsv rather than parquet: pyarrow has no Windows ARM64 wheel
    d = HERE / "data/en_us"
    if not (d / "done").exists() or not list(d.glob("*.wav")):
        d.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FLEURS + "test.tsv") as f:
            ids = {c[1]: c[0] for c in (line.split("\t") for line in f.read().decode("utf-8").splitlines())}
        with urllib.request.urlopen(FLEURS + "audio/test.tar.gz") as f, tarfile.open(fileobj=f, mode="r|gz") as tar:
            for m in tar:  # several recordings share an id: the last one wins
                if m.isfile():
                    x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()))
                    sf.write(d / f"{ids[Path(m.name).name]}.wav", x, sr, subtype="PCM_16")
        (d / "done").write_text("")
    out, total = [], 0
    for w in sorted(d.glob("*.wav")):
        x = sf.read(w, dtype="float32")[0]
        x = x[:len(x) // 512 * 512]
        if total + len(x) > minutes * 960000:
            break
        out.append(x)
        total += len(x)
    return out


def run(model, a, runs, warmup):
    for _ in range(warmup):
        model(a)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        p = model(a)
        ts.append(time.perf_counter() - t)
    return np.asarray(p, dtype=np.float32).reshape(-1), ts


def segments(a, probs):
    """faster-whisper's own post-processing on the given probabilities."""
    import faster_whisper.vad as v
    orig = v.get_speech_timestamps.__globals__["SileroVADModel"]
    v.get_speech_timestamps.__globals__["get_vad_model"] = lambda: (lambda x, *k, **kw: probs)  # newer versions
    v.get_speech_timestamps.__globals__["SileroVADModel"] = lambda *_: (lambda x, *k, **kw: probs)  # older versions
    try:
        return v.get_speech_timestamps(a)
    finally:
        v.get_speech_timestamps.__globals__["SileroVADModel"] = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30, help="minutes of distinct FLEURS audio (the whole test split is ~2 h)")
    ap.add_argument("--audio", help="benchmark a real recording (any format ffmpeg/av decodes) instead of FLEURS clips")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1, help="onnxruntime in faster-whisper is fixed to 1 thread; CT2 SileroVAD is single-threaded too")
    ap.add_argument("--ct2-model", default=str(HERE / "models/silero_vad_ct2"))
    ap.add_argument("--onnx-model", default=str(HERE / "models/silero_vad_v6.onnx"))
    args = ap.parse_args()

    import ctranslate2
    from faster_whisper.vad import SileroVADModel
    if args.audio:
        import av
        with av.open(args.audio) as c:
            rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
            x = np.concatenate([f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)]).astype(np.float32) / 32768
        cl = [x[:len(x) // 512 * 512]]  # one long input
    else:
        cl = clips(args.minutes)
    a = np.concatenate(cl)
    secs = len(a) / 16000
    engines = {"onnxruntime": SileroVADModel(args.onnx_model), "ctranslate2": ctranslate2.models.SileroVAD(args.ct2_model)}

    res, probs = [], {}
    proc = psutil.Process()
    for name, m in engines.items():
        rss0 = proc.memory_info().rss
        p, ts = run(m, a, args.runs, args.warmup)
        probs[name] = p
        mean = statistics.mean(ts)
        res.append({"engine": name, "mean_s": mean, "std_s": statistics.pstdev(ts), "min_s": min(ts), "rtf": mean / secs, "x_realtime": secs / mean,
                    "rss_delta_mb": (proc.memory_info().rss - rss0) / 2**20})
    ref = probs["onnxruntime"]
    seg_ref = segments(a, ref)
    for r in res:
        p = probs[r["engine"]]
        r["max_abs_diff"] = float(np.abs(p - ref).max())
        r["speech_frames_agree_pct"] = float(((p > .5) == (ref > .5)).mean() * 100)
        s = segments(a, p)
        r["segments"] = len(s)
        r["segments_identical"] = s == seg_ref
    # per-clip: one call per utterance, as faster-whisper does per file (state restarts at each clip)
    for r in res:
        m = engines[r["engine"]]
        pc = [np.asarray(m(c), dtype=np.float32).reshape(-1) for c in cl]
        rc = [np.asarray(engines["onnxruntime"](c), dtype=np.float32).reshape(-1) for c in cl] if r["engine"] != "onnxruntime" else pc
        r["clips"] = len(cl)
        r["clips_max_abs_diff"] = max(float(np.abs(p - q).max()) for p, q in zip(pc, rc))
        r["clips_identical_segments"] = sum(segments(c, p) == segments(c, q) for c, p, q in zip(cl, pc, rc))
    base = res[0]["mean_s"]
    for r in res:
        r["speedup_vs_onnxruntime"] = base / r["mean_s"]

    out = {"audio_s": secs, "clips": len(cl), "runs": args.runs, "warmup": args.warmup,
           "hardware": {"cpu": platform.processor() or platform.machine(), "cores": psutil.cpu_count(), "os": platform.platform()},
           "software": {k: version(k) for k in ("ctranslate2", "onnxruntime", "faster-whisper")}, "results": res}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / ("results_%s.json" % Path(args.audio).stem if args.audio else "results.json")).write_text(json.dumps(out, indent=1))
    print(f"{len(cl)} distinct clips, {secs:.0f} s of audio, {args.runs} runs, {out['software']}")
    print(f"{'engine':13} {'mean s':>8} {'±':>7} {'RTF':>8} {'xRT':>7} {'speedup':>8} {'max|dp|':>9} {'frames agree':>13} {'segments':>9} identical")
    for r in res:
        print(f"{r['engine']:13} {r['mean_s']:8.3f} {r['std_s']:7.3f} {r['rtf']:8.5f} {r['x_realtime']:7.0f} {r['speedup_vs_onnxruntime']:7.2f}x {r['max_abs_diff']:9.2e} {r['speech_frames_agree_pct']:12.3f}% {r['segments']:9d} {r['segments_identical']}")
    for r in res:
        print(f"per clip ({r['clips']} clips) {r['engine']}: max|dp| {r['clips_max_abs_diff']:.2e}, identical segments on {r['clips_identical_segments']}/{r['clips']}")


if __name__ == "__main__":
    main()
