import argparse, datetime, gc, html, json, os, platform, statistics, subprocess, time, urllib.request
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).parent
# WMT24++ (google/wmt24pp), English -> Spanish (Mexico), pinned revision
WMT = "https://huggingface.co/datasets/google/wmt24pp/resolve/fd7405c06494bc66a57b25f55d217a72f96e60dc/en-%s.jsonl"
LANG = {"es_MX": "Spanish"}
PROMPT = "Translate English to {lang}: {src}\n{lang}:"
STOP = [1, 107, 108]  # <eos>, <end_of_turn>, newline: one translation per segment


def wmt(pair, n):
    """First `n` non-canary, non-bad-source segments as (source, reference). Cached in data/."""
    f = HERE / "data" / f"en-{pair}.jsonl"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(WMT % pair, f)
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["domain"] != "canary" and not r["is_bad_source"]]
    return [(r["source"], r["target"]) for r in rows[:n]]


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def hardware():
    gpus = sh("nvidia-smi --query-gpu=name --format=csv,noheader")
    return {"cpu": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip() or sh("lscpu | grep -m1 'Model name' | cut -d: -f2").strip()  # arm: no "model name" in /proc/cpuinfo
            or sh("sysctl -n machdep.cpu.brand_string") or platform.machine(),
            "cores": os.cpu_count(), "gpu": [g.strip() for g in gpus.splitlines() if g.strip()], "os": platform.platform()}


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


def batches(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def hf(name, device, threads, compute, batch):
    import torch, transformers as T
    torch.set_num_threads(threads)
    dtype = torch.float16 if compute == "fp16" else torch.float32
    tok = T.AutoTokenizer.from_pretrained(f"google/{name}", padding_side="left")
    m = T.AutoModelForSeq2SeqLM.from_pretrained(f"google/{name}", torch_dtype=dtype).to(device).eval()
    if compute == "int8":
        q = torch.backends.quantized  # macOS arm builds default to engine "none": pick qnnpack/fbgemm explicitly
        if q.engine == "none":
            q.engine = next((e for e in ("qnnpack", "fbgemm", "onednn") if e in q.supported_engines), "none")
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)

    def gen(prompts, beam, max_len):
        out, ntok = [], 0
        for b in batches(prompts, batch):
            x = tok(b, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                ids = m.generate(**x, num_beams=beam, do_sample=False, max_new_tokens=max_len, eos_token_id=STOP)
            ntok += int((ids != tok.pad_token_id).sum())
            out += tok.batch_decode(ids, skip_special_tokens=True)
        return out, ntok
    return lambda *a: timed(lambda: gen(*a))


def ct2(name, device, threads, compute, batch):
    import ctranslate2, transformers as T
    tok = T.AutoTokenizer.from_pretrained(f"google/{name}")
    tr = ctranslate2.Translator(str(HERE / f"models/ct2-{name}"), device=device, intra_threads=threads,
                                compute_type={"fp32": "float32", "fp16": "float16", "int8": "int8"}[compute])

    def gen(prompts, beam, max_len):
        src = [tok.convert_ids_to_tokens(tok.encode(p)) for p in prompts]
        res = tr.translate_batch(src, beam_size=beam, max_decoding_length=max_len, max_batch_size=batch,
                           end_token=tok.convert_ids_to_tokens(STOP))
        hyp = [r.hypotheses[0] for r in res]
        return [tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True) for h in hyp], sum(map(len, hyp))
    return lambda *a: timed(lambda: gen(*a))


# llama.cpp has no T5Gemma architecture, so only HF transformers and CTranslate2 are compared.
BACKENDS = {"hf": hf, "ct2": ct2}


def base(b):
    return b.split("@")[0]  # "ct2@4.9.3": CTranslate2, expected to be installed at that version


COMPUTE = {"cpu": {"hf": ["fp32", "int8"], "ct2": ["fp32", "int8"]}, "cuda": {"hf": ["fp16"], "ct2": ["fp16", "int8"]}, "mps": {"hf": ["fp16"]}}  # mps: Apple GPU, PyTorch only


def available(b, device):
    if device == "cpu":
        return True
    if device == "mps":
        if b != "hf":
            return False  # no MPS backend in CTranslate2; llama.cpp here is built without Metal
        import torch
        return torch.backends.mps.is_available()
    if b == "hf":
        import torch
        return torch.cuda.is_available()
    import ctranslate2
    return ctranslate2.get_cuda_device_count() > 0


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
ap.add_argument("--backends", default="hf,ct2")
ap.add_argument("--models", default="t5gemma-b-b-prefixlm-it,t5gemma-2b-2b-prefixlm-it")
ap.add_argument("--beams", default="1", help="beam sizes, e.g. 1,4")
ap.add_argument("--compute", default="all", help="all = every compute type each engine supports, or e.g. int8")
ap.add_argument("--langs", default="es_MX")
ap.add_argument("--segments", type=int, default=20, help="max segments per language")
ap.add_argument("--max-len", type=int, default=256, help="max generated tokens per segment")
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--device", default="all", choices=["all", "cpu", "cuda", "mps"], help="all = every device available")
ap.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2))
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()

import sacrebleu

data = {c: wmt(c, a.segments) for c in a.langs.split(",")}
out_dir = HERE / "results"
out_dir.mkdir(exist_ok=True)
beams = list(map(int, a.beams.split(",")))
plan = []
for device in ("cpu", "cuda", "mps") if a.device == "all" else (a.device,):
    for b in a.backends.split(","):
        if not available(base(b), device):
            continue
        for compute in COMPUTE[device][base(b)]:
            if a.compute in ("all", compute) and (compute != "int8" or int8_ok(b, device)):
                plan += [(device, compute, model, b) for model in a.models.split(",")]
hw = hardware()
prev = json.loads((out_dir / "results.json").read_text()) if (out_dir / "results.json").exists() else {}  # resume: a later pass (e.g. another CTranslate2 build) adds to earlier results
rows = [tuple(r) + (None,) * (14 - len(r)) for r in prev.get("rows", [])]  # older files have no avg_tokens
avg_tokens = lambda v: "" if v is None else f"{v:.1f}"
done = {(r[0], r[1], r[3], r[2]) for r in rows}
plan = [p for p in plan if p not in done]
total = len(rows) + len(plan) * len(beams) * len(data)
# row: (device, compute, engine, model, beam, lang, avg, std, tokens/s, bleu, rss_mb, rss_std_mb, avg_tokens, threads)


def wins(r, i, n):
    """Is r the best of its peers on column i? Peers: same device, compute type, model, beam and language (at least 2 needed); higher is better for tokens/s and BLEU, lower for time."""
    ps = [x for x in rows if (x[0], x[1], x[3], x[4], x[5]) == (r[0], r[1], r[3], r[4], r[5])]
    return len(ps) > 1 and round(r[i], n) == (max if i in (8, 9) else min)(round(x[i], n) for x in ps)


def report():
    vers = {"transformers": version("transformers"), "torch": version("torch"), "sacrebleu": version("sacrebleu")}
    vers = {**prev.get("versions", {}), **vers}
    for b in a.backends.split(","):
        if base(b) == "ct2":
            tag = b.split("@")[1] if "@" in b else ""
            vers["ctranslate2" + (f"@{tag}" if tag and not tag[0].isdigit() else "")] = version("ctranslate2")
    (out_dir / "results.json").write_text(json.dumps({
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "hardware": hw, "versions": vers,
        "settings": {"threads": a.threads, "runs": a.runs, "batch": a.batch, "segments": a.segments, "max_len": a.max_len},
        "columns": ["device", "compute", "engine", "model", "beam", "lang", "avg_s", "std_s", "tokens_per_s", "bleu", "rss_mb", "rss_std_mb", "avg_tokens", "threads"], "rows": rows}, indent=1))
    NAMES = {"hf": "HF transformers", "ct2": "CTranslate2"}
    name = lambda e: f"{NAMES[base(e)]} {e.split('@')[1]}" if "@" in e else NAMES[e]
    sections = ""
    for device in dict.fromkeys(r[0] for r in rows):
        for group in ("int8", "float"):
            rs = [r for r in rows if r[0] == device and (r[1] == "int8") == (group == "int8")]
            if not rs:
                continue
            body = ""
            for m, beam, lang in dict.fromkeys((r[3], r[4], r[5]) for r in rs):
                grp = [r for r in rs if (r[3], r[4], r[5]) == (m, beam, lang)]
                td = lambda r, i, n: f"<td class={'acc' if i == 9 else 'win'}>{r[i]:.{n}f}</td>" if wins(r, i, n) else f"<td>{r[i]:.{n}f}</td>"
                for k, r in enumerate(grp):
                    head = f"<th rowspan={len(grp)}>{m}</th><th rowspan={len(grp)}>{beam}</th>" if k == 0 else ""
                    body += f"<tr>{head}<th>{name(r[2])}</th><td>{r[1]}</td><td>{'' if r[13] is None else r[13]}</td>{td(r, 9, 2)}{td(r, 6, 2)}<td>{r[7]:.2f}</td>{td(r, 8, 1)}<td>{avg_tokens(r[12])}</td><td>{r[10]:.0f}</td><td>{r[11]:.0f}</td></tr>"
            sections += f"<h2>{device} / {group}</h2><table><tr><th>model</th><th>beam</th><th>engine</th><th>compute</th><th>threads</th><th>BLEU</th><th>avg time s</th><th>std s</th><th>tokens/s</th><th>avg tokens</th><th>RSS MB</th><th>RSS std MB</th></tr>{body}</table>"
    (out_dir / "results.html").write_text(f"""<!doctype html><meta charset=utf-8><title>T5Gemma benchmark</title>
    <meta name=color-scheme content='light dark'><style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse;margin-bottom:2em}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}td.win{{background:rgba(46,160,67,.35)}}td.acc{{background:rgba(88,166,255,.35)}}</style>
    <h1>T5Gemma benchmark</h1><p>{html.escape(f"{hw['cpu']} ({hw['cores']} cores), GPU: {', '.join(hw['gpu']) or 'none'}, {hw['os']}")}<br>
    threads={a.threads} runs={a.runs} batch={a.batch} segments={a.segments}</p>{sections}""")


for device, compute, model, b in plan:
    print(f"loading {b} {model} {compute} on {device}...", flush=True)
    run = BACKENDS[base(b)](model, device, a.threads, compute, a.batch)
    first = next(iter(data.values()))[:2]
    run([PROMPT.format(lang="Spanish", src=s) for s, _ in first], beams[0], a.max_len)  # warm-up at the measured beam
    for beam in beams:
        for cfg, segs in data.items():
            prompts = [PROMPT.format(lang=LANG[cfg], src=s) for s, _ in segs]
            runs, mems = zip(*[with_rss(lambda: run(prompts, beam, a.max_len)) for _ in range(a.runs)])
            times = [t for _, t in runs]
            avg, std = statistics.mean(times), (statistics.stdev(times) if len(times) > 1 else 0.0)
            hyp = [h.strip() for h in runs[0][0][0]]
            bleu = sacrebleu.corpus_bleu(hyp, [[r for _, r in segs]], tokenize="13a").score
            (out_dir / f"{device}-{compute}-{b}-{model}-b{beam}-{cfg}.txt").write_text("\n".join(h.replace("\n", " ") for h in hyp) + "\n", encoding="utf-8")
            rss, rss_std = statistics.mean(mems), (statistics.stdev(mems) if len(mems) > 1 else 0.0)
            rows.append((device, compute, b, model, beam, cfg, avg, std, runs[0][0][1] / avg, bleu, rss, rss_std, runs[0][0][1] / len(segs), a.threads))  # avg_tokens: generated tokens per segment, since tokens/s depends on it
            print(f"[{len(rows)}/{total}] {device} {compute} {b} {model} beam={beam} {cfg}: {avg:.2f}±{std:.2f}s {rows[-1][8]:.1f} tok/s BLEU {bleu:.2f} RSS {rss:.0f}±{rss_std:.0f}MB", flush=True)
    del run
    gc.collect()
    report()

report()
print("\nwrote", out_dir / "results.json", out_dir / "results.html")
