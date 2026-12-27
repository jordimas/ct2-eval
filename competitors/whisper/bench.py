import argparse, datetime, gc, html, io, json, os, platform, re, statistics, subprocess, time, wave
from importlib.metadata import version
from functools import cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/%s/test-00000-of-00001.parquet"  # official parquet shard (the old pin on the auto-converted refs/convert/parquet revision was garbage-collected)
FLEURS_DIR = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/%s/%s"
LANG = {"en_us": "en", "es_419": "es"}


def fleurs(cfg, seconds):
    """First FLEURS test utterances totalling <= `seconds` of audio, as (wav, reference) pairs. Cached in data/.
    Same utterances and order as the official parquet shard (sorted by file name), but read from the TSV + tar.gz of the same revision:
    no `datasets`/pyarrow, which has no Windows ARM64 wheel."""
    import shutil, tarfile, urllib.request
    import soundfile as sf
    d = HERE / "data" / cfg
    if not (d / "ref.tsv").exists():
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "_tar"
        with urllib.request.urlopen(FLEURS_DIR % (cfg, "test.tsv")) as r:
            rows = sorted((l.split("\t") for l in r.read().decode("utf-8").splitlines()), key=lambda x: x[1])  # id, file name, raw text, text, ...
        with urllib.request.urlopen(FLEURS_DIR % (cfg, "audio/test.tar.gz")) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
            for m in t:
                if m.isfile():
                    m.name = Path(m.name).name
                    t.extract(m, tmp)
        total, refs = 0, []
        for r in rows:
            n = sf.info(tmp / r[1]).frames / 16000
            if total + n > seconds:
                break
            total += n
            x, sr = sf.read(tmp / r[1])
            sf.write(d / f"{r[0]}.wav", x, sr, subtype="PCM_16")
            refs.append(f"{r[0]}\t{r[3]}")
        shutil.rmtree(tmp)
        (d / "ref.tsv").write_text("\n".join(refs) + "\n")
    return [(d / f"{i}.wav", t) for i, t in (l.split("\t") for l in (d / "ref.tsv").read_text().splitlines())]


@cache
def load(path):
    w = wave.open(str(path))
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def chunks(path):
    a = load(path)
    return [a[i:i + 480000] for i in range(0, len(a), 480000)]  # 30 s windows


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (AttributeError, ValueError, OSError):  # Windows
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(6)]
        ms = MS()
        ms.l = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return round(ms.total / 2**30)


def whisper_cli():
    for d in ("whisper.cpp/build/bin", "whisper.cpp/build/bin/Release"):  # Release/: MSVC
        for e in ("whisper-cli", "whisper-cli.exe"):
            if (HERE / d / e).exists():
                return HERE / d / e
    return HERE / "whisper.cpp/build/bin/whisper-cli"


def hardware():
    gpus = sh("nvidia-smi --query-gpu=name --format=csv,noheader") or sh("rocminfo | awk '/Marketing Name/{n=$0} /Device Type: *GPU/{print n}' | cut -d: -f2 | sort -u")
    return {"cpu": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip() or sh("sysctl -n machdep.cpu.brand_string"), "cores": os.cpu_count(),
            "ram_gb": ram_gb(),
            "gpu": [g.strip() for g in gpus.splitlines() if g.strip()], "os": platform.platform()}


def timed(f):
    t = time.perf_counter()
    return f(), time.perf_counter() - t


def with_rss(f, children_only=False):
    """Run f() -> (result, peak resident memory in MB), sampled every 20 ms. children_only: count only child
    processes (the whisper.cpp / llama.cpp CLIs), so the Python harness itself is not charged to them."""
    import psutil, threading
    me, peak, stop = psutil.Process(), [0], threading.Event()

    def rss():
        total = 0
        try:
            procs = me.children(recursive=True) if children_only else [me]
            for p in procs:
                try:
                    total += p.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        return total

    def poll():
        while not stop.is_set():
            peak[0] = max(peak[0], rss())
            stop.wait(0.02)
    t = threading.Thread(target=poll)
    t.start()
    try:
        r = f()
    finally:
        stop.set()
        t.join()
    return r, max(peak[0], rss()) / 2**20


def cpp(name, device, threads, compute):
    def run(path, lang, beam):
        cmd = [whisper_cli(), "-m", HERE / f"models/ggml-{name}{'-q8_0' if compute == 'int8' else ''}.bin", "-f", path,
               "-l", lang, "-bs", beam, "-t", threads, "-nt", "-nf"] + (["-ng"] if device == "cpu" else [])
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
        t = dict(re.findall(r"(load|total) time =\s*([\d.]+) ms", r.stderr))
        return r.stdout.strip(), (float(t["total"]) - float(t["load"])) / 1000  # exclude model load
    return run


def hf(name, device, threads, compute):
    import torch, transformers as T
    torch.set_num_threads(threads)
    dtype = torch.float16 if compute == "fp16" else torch.float32
    p = T.WhisperProcessor.from_pretrained(f"openai/whisper-{name}")
    m = T.WhisperForConditionalGeneration.from_pretrained(f"openai/whisper-{name}", torch_dtype=dtype).to(device).eval()
    if compute == "int8":
        q = torch.backends.quantized  # macOS arm builds default to engine "none": pick qnnpack/fbgemm explicitly
        if q.engine == "none":
            q.engine = next((e for e in ("qnnpack", "fbgemm", "onednn") if e in q.supported_engines), "none")
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)

    return transcription(p, m, device, dtype)


def transcription(p, m, device, dtype):
    import torch
    def gen(path, lang, beam):
        out = []
        for c in chunks(path):
            f = p(c, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)
            with torch.no_grad():
                ids = m.generate(f, language=lang, task="transcribe", num_beams=beam, do_sample=False)
            out += p.batch_decode(ids, skip_special_tokens=True)
        return " ".join(s.strip() for s in out)
    return lambda *a: timed(lambda: gen(*a))


def ct2(name, device, threads, compute):
    import ctranslate2, transformers as T
    p = T.WhisperProcessor.from_pretrained(f"openai/whisper-{name}")
    m = ctranslate2.models.Whisper(str(HERE / f"models/ct2-{name}"), device=device, intra_threads=threads,
                                  compute_type={"fp32": "float32", "fp16": "float16", "int8": "int8"}[compute])

    def gen(path, lang, beam):
        prompt = p.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])
        out = []
        for c in chunks(path):
            f = p(c, sampling_rate=16000, return_tensors="np").input_features
            r = m.generate(ctranslate2.StorageView.from_array(f), [prompt], beam_size=beam)
            out.append(p.decode(r[0].sequences_ids[0], skip_special_tokens=True).strip())
        return " ".join(out)
    return lambda *a: timed(lambda: gen(*a))


# OpenVINO's official Whisper exports, pinned by weight precision.
OV_REVISIONS = {
    "tiny": {"fp16": "44662d68573bd732e50fc295d1c1ec47e77f67df", "int8": "a850762d97243dee30f46ca309720541af619ab0"},
    "base": {"fp16": "84fbe975a79a8c996fd32c036558f29e2db6670f", "int8": "0606293f0511136ada21755a265492f623a934b8"},
    "small": {"fp16": "2410d022171ca8a97343182f88eec8807a324db9", "int8": "5b831719e093f86e1970be663e524fe001489f9b"},
    "medium": {"fp16": "eddc8397f55af66a5c4e411893e1b21caf187f0b", "int8": "8d43cce846729381f56bd45a1c70925cee2222ff"},
    "large-v2": {"fp16": "bb163820f2a615bdf4418b2c6faafd076c24c632", "int8": "64d610787b33f4cfdb7503642b009903c0a920f8"},
    "large-v3": {"fp16": "220761e60602a5ca694c409d5f424563b75d6820", "int8": "5603442ef51120fc1d5bb6c8749d01592b14acb5"},
    "large-v3-turbo": {"fp16": "0250c28d68c7c10d6b5cb39707e876c0c66ab6f8", "int8": "b568445dd5dc8c695bde596f8acbb4694fd6ba64"},
}


def openvino(name, device, threads, compute):
    import openvino_genai
    from huggingface_hub import snapshot_download
    model = snapshot_download(f"OpenVINO/whisper-{name}-{compute}-ov", revision=OV_REVISIONS[name][compute])
    pipe = active_beam = None

    def gen(path, lang, beam):
        nonlocal pipe, active_beam
        if beam != active_beam:  # compile during warm-up, with fresh decoder state for each beam
            pipe = None
            pipe = openvino_genai.WhisperPipeline(model, "CPU", INFERENCE_NUM_THREADS=threads, NUM_STREAMS=1)
            active_beam = beam
        return " ".join(pipe.generate(c, language=f"<|{lang}|>", task="transcribe", num_beams=beam,
                                      do_sample=False, return_timestamps=False).texts[0].strip()
                        for c in chunks(path))
    return lambda *a: timed(lambda: gen(*a))


def sherpa(name, device, threads, compute):
    """sherpa-onnx (ONNX Runtime, CPU). Greedy search only: beam is ignored, so only beam 1 is run."""
    import sherpa_onnx
    d = HERE / f"models/sherpa-{name}"
    sfx = ".int8.onnx" if compute == "int8" else ".onnx"
    cache = {}

    def run(path, lang, beam):
        if lang not in cache:
            cache[lang] = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(d / f"{name}-encoder{sfx}"), decoder=str(d / f"{name}-decoder{sfx}"), tokens=str(d / f"{name}-tokens.txt"),
                language=lang, task="transcribe", num_threads=threads, decoding_method="greedy_search")

        def gen():
            out = []
            for c in chunks(path):
                s = cache[lang].create_stream()
                s.accept_waveform(16000, c)
                cache[lang].decode_stream(s)
                out.append(s.result.text.strip())
            return " ".join(out)
        return timed(gen)
    return run


def ort(name, device, threads, compute):
    import torch
    import onnxruntime
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import WhisperProcessor

    torch.set_num_threads(threads)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    processor = WhisperProcessor.from_pretrained(f"openai/whisper-{name}")
    model = ORTModelForSpeechSeq2Seq.from_pretrained(
        HERE / f"models/ort-{name}", provider="CUDAExecutionProvider",
        session_options=options, use_io_binding=True, use_cache=True,
    )
    for part in (model.encoder, model.decoder, model.decoder_with_past):
        if part is None or part.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Whisper requires CUDA for all three ONNX sessions")
        part.session.disable_fallback()
    print("CUDAExecutionProvider active for encoder, decoder and cached decoder")
    return transcription(processor, model, device, torch.float16)


BACKENDS = {"openvino": openvino, "ort": ort, "cpp": cpp, "hf": hf, "ct2": ct2, "sherpa": sherpa}  # sherpa is opt-in: --backends sherpa (see README)


def base(b):
    return b.split("@")[0]  # "ct2@4.9.3": CTranslate2, expected to be installed at that version
# Compute types each engine supports per device (cpp "fp16" = ggml f16 weights, "int8" = q8_0; hf int8 = torch dynamic quantization, CPU only).
COMPUTE = {"cpu": {"openvino": ["fp16", "int8"], "cpp": ["fp16", "int8"], "hf": ["fp32", "int8"], "ct2": ["fp32", "int8"], "sherpa": ["fp32", "int8"]},
           "cuda": {"ort": ["fp16"], "cpp": ["fp16", "int8"], "hf": ["fp16"], "ct2": ["fp16", "int8"]},
           "mps": {"hf": ["fp16"]}}  # Apple GPU (Metal Performance Shaders): PyTorch only


def available(b, device):
    if b == "ort":
        return device == "cuda"
    if device == "cpu":
        return True
    if b in ("sherpa", "openvino"):
        return False  # CPU only here
    if device == "mps":
        if b != "hf":
            return False  # CTranslate2 has no MPS backend; whisper.cpp here is built without Metal
        import torch
        return torch.backends.mps.is_available()
    if b == "hf":
        import torch
        return torch.cuda.is_available()
    if b == "ct2":
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    return any(list(HERE.glob(f"whisper.cpp/build/**/libggml-{g}*")) for g in ("cuda", "hip", "vulkan"))  # cpp: built with a GPU backend


def int8_ok(b, device):
    """int8 needs a torch quantized engine (hf) or CTranslate2 int8 kernels (ct2); Windows ARM64 has neither."""
    if base(b) == "hf":
        import torch
        return any(e in torch.backends.quantized.supported_engines for e in ("qnnpack", "fbgemm", "onednn"))
    if base(b) == "ct2" and device == "cpu":
        import ctranslate2
        return "int8" in ctranslate2.get_supported_compute_types("cpu")
    return True


ap = argparse.ArgumentParser()
ap.add_argument("--backends", default="cpp,hf,ct2")
ap.add_argument("--models", default="medium,large-v3")
ap.add_argument("--beams", default="5", help="beam sizes, e.g. 1,5 (5 is the faster-whisper / openai-whisper default)")
ap.add_argument("--compute", default="all", help="all = every compute type each engine supports, or e.g. int8")
ap.add_argument("--langs", default="en_us")
ap.add_argument("--seconds", type=int, default=120, help="max audio per language")
ap.add_argument("--device", default="all", choices=["all", "cpu", "cuda", "mps"], help="all = every device available")
ap.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2))
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()

import jiwer
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
norm = BasicTextNormalizer()

data = {c: fleurs(c, a.seconds) for c in a.langs.split(",")}
out_dir = HERE / "results"
out_dir.mkdir(exist_ok=True)
beams = list(map(int, a.beams.split(",")))
plan = []
for d in ["cpu", "cuda", "mps"] if a.device == "all" else [a.device]:
    for b in a.backends.split(","):
        if available(base(b), d):
            for c in COMPUTE[d][base(b)]:
                for m in a.models.split(","):
                    if a.compute not in ("all", c):
                        continue
                    if c == "int8" and not int8_ok(b, d):
                        print(f"skipping {b} {m} int8: not supported on this machine")  # Windows ARM64
                        continue
                    if base(b) == "openvino" and m not in OV_REVISIONS:
                        print(f"skipping OpenVINO {m}: no pinned export")
                        continue
                    if base(b) == "sherpa" and not (HERE / f"models/sherpa-{m}/{m}-encoder{'.int8' if c == 'int8' else ''}.onnx").exists():
                        print(f"skipping sherpa {m} {c}: model file not found")  # e.g. large-v3 ships int8 only
                        continue
                    plan.append((d, c, m, b))
        else:
            print(f"skipping {b} on {d}: not available")
hdr = ["device", "compute", "backend", "model", "beam", "lang", "mean_s", "std_s", "rtf", "wer_pct", "rss_mb", "rss_std_mb", "threads"]
prev = out_dir / "results.json"  # resume: keep earlier results and skip what is already done (delete the file to rerun)
prev_json = json.load(open(prev)) if prev.exists() else {}
prev_software = prev_json.get("software", {})
for b in a.backends.split(","):  # ct2@x.y.z must run in an environment with that CTranslate2 version
    if "@" in b and b.split("@")[1][0].isdigit():  # a non-numeric tag (ct2@new) labels a custom build: no version check
        import ctranslate2
        assert ctranslate2.__version__ == b.split("@")[1], f"{b}: installed CTranslate2 is {ctranslate2.__version__}"
rows = [tuple(r.get(k, r.get("median_s") if k == "mean_s" else None) for k in hdr) for r in prev_json.get("results", [])]  # older files: median_s, no std_s
done = {(r[0], r[1], r[3], r[2]) for r in rows}
plan = [p for p in plan if p not in done]
total = len(rows) + sum(1 if p[3] == 'sherpa' else len(beams) for p in plan) * len(data)

def wins(r, i, n):
    """Is r the lowest of its peers on column i? Peers: same device, compute type, model, beam and language (at least 2 needed)."""
    ps = [x for x in rows if x[i] is not None and (x[0], x[1], x[3], x[4], x[5]) == (r[0], r[1], r[3], r[4], r[5])]
    return r[i] is not None and len(ps) > 1 and round(r[i], n) == min(round(x[i], n) for x in ps)


def report():
    whisper_cpp = sh(f"git -C {HERE}/whisper.cpp describe --tags") if "cpp" in a.backends else prev_software.get("whisper.cpp")
    hw = hardware()
    json.dump({"date": datetime.datetime.now().astimezone().isoformat(), "hardware": hw,
               "software": {**prev_software, "python": platform.python_version(), "whisper.cpp": whisper_cpp,
                            **({p: version(p) for p in ("openvino", "openvino-genai")} if "openvino" in a.backends.split(",") else {}),
                            **({p: version(p) for p in ("onnxruntime-gpu", "optimum-onnx")} |
                               {"ort_transformers": version("transformers")} if a.backends == "ort" else
                               {p: version(p) for p in ("transformers", "torch")}),
                            "ctranslate2": sorted(set(prev_software.get("ctranslate2") or []) | ({version("ctranslate2")} if "ct2" in map(base, a.backends.split(",")) else set()))},
               "settings": vars(a), "results": [dict(zip(hdr, r)) for r in rows]},
              open(out_dir / "results.json", "w"), indent=2, default=str)
    NAMES = {"openvino": "OpenVINO GenAI", "ort": "ONNX Runtime", "cpp": "whisper.cpp", "hf": "HF transformers", "ct2": "CTranslate2", "sherpa": "sherpa-onnx", "ct2new": "CTranslate2 (new build)"}
    name = lambda e: f"{NAMES[base(e)]} {e.split('@')[1]}" if "@" in e else NAMES[e]
    sections = ""
    for device, group, beam in dict.fromkeys((r[0], "int8" if r[1] == "int8" else "float", r[4]) for r in rows):  # one table per device, compute class and beam size (sherpa-onnx is greedy-only: beam 1)
        rs = [r for r in rows if r[0] == device and (r[1] == "int8") == (group == "int8") and r[4] == beam]
        if not rs:
            continue
        body = ""
        for m, beam, lang in dict.fromkeys((r[3], r[4], r[5]) for r in rs):
            grp = [r for r in rs if (r[3], r[4], r[5]) == (m, beam, lang)]
            mem = lambda r: "<td></td><td></td>" if r[10] is None else f"<td>{r[10]:.0f}</td><td>{r[11]:.0f}</td>"

            def td(r, i):
                v = f"{r[i]:.{3 if i == 8 else 2}f}"
                return f"<td class={'acc' if i == 9 else 'win'}>{v}</td>" if wins(r, i, 3) else f"<td>{v}</td>"
            for k, r in enumerate(grp):
                std = "" if r[7] is None else format(r[7], ".2f")
                body += f"<tr>{f'<th rowspan={len(grp)}>{m}</th><th rowspan={len(grp)}>{beam}</th>' if k == 0 else ''}<th>{name(r[2])}</th><td>{r[1]}</td><td>{'' if r[12] is None else r[12]}</td>{td(r, 9)}{td(r, 6)}<td>{std}</td>{td(r, 8)}{mem(r)}</tr>"
        win = []
        for beam in dict.fromkeys(r[4] for r in rs):
            rb = [r for r in rs if r[4] == beam]
            engines = list(dict.fromkeys(r[2] for r in rb))
            models = [m for m in dict.fromkeys(r[3] for r in rb) if all(any((r[2], r[3]) == (e, m) for r in rb) for e in engines)]
            if len(engines) < 2 or not models:
                continue

            def best(i, n):
                v = {e: round(sum(r[i] for r in rb if r[2] == e and r[3] in models) / len(models), n) for e in engines}
                top = [e for e in engines if v[e] == min(v.values())]
                return f"all engines tied ({v[top[0]]:.{n}f})" if len(top) == len(engines) else ", ".join(f"{name(e)} ({v[e]:.{n}f})" for e in top)
            win.append(f"<li><b>Beam {beam}</b> (mean over {', '.join(models)})<ul><li>Fastest, mean RTF: {best(8, 3)}</li><li>Most accurate, mean WER %: {best(9, 2)}</li></ul></li>")
        win = f"<div class=win-line><b>Winner</b><ul>{''.join(win)}</ul></div>" if win else ""
        sections += f"<h2>{device} / {group} / beam {beam}</h2><table><tr><th>model</th><th>beam</th><th>engine</th><th>compute</th><th>threads</th><th>WER %</th><th>avg time s</th><th>std s</th><th>RTF</th><th>RSS MB</th><th>RSS std MB</th></tr>{body}</table>{win}"
    (out_dir / "results.html").write_text(f"""<!doctype html><meta charset=utf-8><title>Whisper benchmark</title>
    <meta name=color-scheme content='light dark'><style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse;margin-bottom:2em}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}td.win{{background:rgba(46,160,67,.35)}}td.acc{{background:rgba(88,166,255,.35)}}div.win-line{{background:rgba(46,160,67,.2);padding:6px 10px;display:inline-block}}</style>
    <h1>Whisper benchmark</h1><p>{html.escape(f"{hw['cpu']} ({hw['cores']} cores, {hw['ram_gb']} GB), GPU: {', '.join(hw['gpu']) or 'none'}, {hw['os']}")}<br>
    threads={a.threads} runs={a.runs}</p>{sections}""")


for device, compute, model, b in plan:
    print(f"loading {b} {model} {compute} on {device}...", flush=True)
    run = BACKENDS[base(b)](model, device, a.threads, compute)
    wav0 = next(iter(data.values()))[0][0]
    if b != "openvino":
        run(wav0, "en", 1 if b == "sherpa" else beams[0])
    for beam in [1] if b == "sherpa" else beams:  # sherpa-onnx: greedy only
        for cfg, utts in data.items():
            try:
                if b == "openvino":
                    run(utts[0][0], LANG[cfg], beam)
                runs, mems = zip(*[with_rss(lambda: [run(w, LANG[cfg], beam) for w, _ in utts], base(b) == "cpp") for _ in range(a.runs)])
            except RuntimeError as exc:
                if not (b == "openvino" and beam > 1 and platform.machine().lower() in ("arm64", "aarch64")
                        and "could not create a primitive descriptor for the matmul primitive" in str(exc)):
                    raise
                print(f"::warning::OpenVINO ARM MatMul unsupported for {model} {compute} beam={beam} {cfg}, skipping")
                continue
            totals = [sum(t for _, t in r) for r in runs]
            avg, std = statistics.mean(totals), (statistics.stdev(totals) if len(totals) > 1 else 0.0)
            hyp = [norm(h) for h, _ in runs[0]]
            wer = jiwer.wer([norm(t) for _, t in utts], hyp)
            (out_dir / f"{device}-{compute}-{b}-{model}-b{beam}-{cfg}.txt").write_text("\n".join(hyp) + "\n")
            rows.append((device, compute, b, model, beam, cfg, avg, std, avg / sum(len(load(w)) / 16000 for w, _ in utts), 100 * wer,
                         statistics.mean(mems), statistics.stdev(mems) if len(mems) > 1 else 0.0, a.threads))
            print(f"[{len(rows)}/{total}] {device} {compute} {b} {model} beam={beam} {cfg}: {avg:.2f}±{std:.2f}s RTF {rows[-1][8]:.3f} WER {rows[-1][9]:.2f}% RSS {rows[-1][10]:.0f}±{rows[-1][11]:.0f}MB", flush=True)
    del run
    gc.collect()
    report()  # refresh results.json / results.html after each engine/compute/model

report()
print("\nwrote", out_dir / "results.json", out_dir / "results.html")
