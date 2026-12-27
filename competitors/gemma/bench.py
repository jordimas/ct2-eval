import argparse, collections, datetime, gc, html, json, os, platform, re, statistics, string, subprocess, time, urllib.request
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).parent
# Same model, dataset and prompt as the CTranslate2 release gate (gemma_generation)
MODEL = {"gemma-3-270m": ("unsloth/gemma-3-270m", "edcf1fe394ee1168e7c5538afd104cfb1f7947e6"),  # ungated mirror of google/gemma-3-270m
         "gemma-3-1b-it": ("jordimas/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752")}
PROMPT = "Context: {context} Question: {question} Answer:"
MAX_CTX = 400  # context tokens kept, so "Question: ... Answer:" is never cut
# Second task, as in the T5Gemma benchmark: WMT24++ (google/wmt24pp) English -> Spanish (Mexico), pinned revision. Long generations, scored with BLEU.
WMT = "https://huggingface.co/datasets/google/wmt24pp/resolve/fd7405c06494bc66a57b25f55d217a72f96e60dc/en-es_MX.jsonl"
TRANSLATE_PROMPT = "Translate English to Spanish: {src}\nSpanish:"
STOP = [1, 106, 107, 108]  # <eos>, <end_of_turn>, "\n", "\n\n": one translation per segment


SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"  # SQuAD v1.1 dev set, same order as the HF validation split


def squad(n, tok):
    """First `n` shuffled (seed 42, as datasets' shuffle) SQuAD validation prompts as (prompt, [gold answers]). Cached in data/.
    Plain JSON instead of `datasets`: pyarrow has no Windows ARM64 wheel."""
    import numpy as np
    f = HERE / "data" / "squad-dev-v1.1.json"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(SQUAD, f)
    rows = [(p["context"], q["question"], [a["text"] for a in q["answers"]])
            for art in json.loads(f.read_text(encoding="utf-8"))["data"] for p in art["paragraphs"] for q in p["qas"]]
    out = []
    for i in np.random.default_rng(42).permutation(len(rows))[:n]:
        c, q, a = rows[i]
        c = tok.decode(tok.encode(c, add_special_tokens=False)[:MAX_CTX])
        out.append((PROMPT.format(context=c, question=q), a))
    return out


def wmt(n):
    """First `n` non-canary, non-bad-source segments as (prompt, [reference]). Cached in data/."""
    f = HERE / "data" / "en-es_MX.jsonl"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(WMT, f)
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
    return [(TRANSLATE_PROMPT.format(src=r["source"]), [r["target"]]) for r in rows if r["domain"] != "canary" and not r["is_bad_source"]][:n]


def bleu(preds, golds):
    import sacrebleu
    return sacrebleu.corpus_bleu([p.strip().split("\n")[0] for p in preds], [[g[0] for g in golds]], tokenize="13a").score


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def f1(pred, golds):
    """SQuAD token F1 of the first line of the generation, best over the gold answers."""
    p = norm(pred.strip().split("\n")[0]).split()
    best = 0.0
    for g in golds:
        g = norm(g).split()
        c = sum((collections.Counter(p) & collections.Counter(g)).values())
        if c:
            pr, rc = c / len(p), c / len(g)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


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


def llama_completion():
    for d in ("llama.cpp/build/bin", "llama.cpp/build/bin/Release"):  # Release/: MSVC
        for e in ("llama-completion", "llama-completion.exe"):
            if (HERE / d / e).exists():
                return HERE / d / e
    return HERE / "llama.cpp/build/bin/llama-cli"


# Each engine returns run(prompts, max_new) -> ([generated text], generated tokens, seconds)
def hf(name, device, threads, compute):
    import torch, transformers as T
    torch.set_num_threads(threads)
    hf_id, rev = MODEL[name]
    dtype = torch.float16 if compute == "fp16" else torch.float32
    tok = T.AutoTokenizer.from_pretrained(hf_id, revision=rev)
    m = T.AutoModelForCausalLM.from_pretrained(hf_id, revision=rev, dtype=dtype).to(device).eval()
    if compute == "int8":
        q = torch.backends.quantized  # macOS arm builds default to engine "none": pick qnnpack/fbgemm explicitly
        if q.engine == "none":
            q.engine = next((e for e in ("qnnpack", "fbgemm", "onednn") if e in q.supported_engines), "none")
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)

    def gen(prompts, max_new):
        out, ntok = [], 0
        for p in prompts:
            x = tok(p, return_tensors="pt").to(device)
            with torch.no_grad():
                ids = m.generate(**x, do_sample=False, num_beams=1, max_new_tokens=max_new, max_length=None, eos_token_id=STOP if a.task == "translate" else None)[0, x.input_ids.shape[1]:]
            ntok += len(ids)
            out.append(tok.decode(ids, skip_special_tokens=True))
        return out, ntok
    return lambda *a: (lambda r, t: (*r, t))(*timed(lambda: gen(*a)))


def ct2(name, device, threads, compute):
    import ctranslate2, transformers as T
    hf_id, rev = MODEL[name]
    tok = T.AutoTokenizer.from_pretrained(hf_id, revision=rev)
    g = ctranslate2.Generator(str(HERE / f"models/ct2-{name}"), device=device, intra_threads=threads,
                              compute_type={"fp32": "float32", "fp16": "float16", "int8": "int8"}[compute])

    def gen(prompts, max_new):
        src = [tok.convert_ids_to_tokens(tok.encode(p)) for p in prompts]
        res = g.generate_batch(src, max_length=max_new, sampling_topk=1, beam_size=1, include_prompt_in_result=False, max_batch_size=1,
                               end_token=tok.convert_ids_to_tokens(STOP) if a.task == "translate" else None)
        return [tok.decode(r.sequences_ids[0], skip_special_tokens=True) for r in res], sum(len(r.sequences_ids[0]) for r in res)
    return lambda *a: (lambda r, t: (*r, t))(*timed(lambda: gen(*a)))


def cpp(name, device, threads, compute):
    model = HERE / f"models/{name}-{'q8_0' if compute == 'int8' else 'f16'}.gguf"

    def gen(prompts, max_new):
        out, ntok, secs = [], 0, 0.0
        for p in prompts:
            cmd = [llama_completion(), "-m", model, "-p", p, "-n", max_new, "--temp", "0", "-t", threads, "-c", 2048,
                   "-no-cnv", "--no-display-prompt", "--no-warmup", "--perf"] + (["-ngl", "0"] if device == "cpu" else []) + (["-r", "\n"] if a.task == "translate" else [])
            r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, stdin=subprocess.DEVNULL,
                               env={**os.environ, "LC_ALL": "C"})  # C locale: "." decimal separator in the timings
            ms = {k: float(v) for k, v in re.findall(r"\b(prompt eval|eval) time =\s*([\d.]+) ms", r.stderr)}
            runs = int(re.search(r"\beval time =\s*[\d.]+ ms /\s*(\d+) runs", r.stderr).group(1))
            out.append(r.stdout.removesuffix(" [end of text]"))
            ntok += runs + 1  # `runs` counts the decoded tokens after the first one
            secs += (ms["prompt eval"] + ms["eval"]) / 1000  # exclude model load
        return out, ntok, secs
    return gen


def tiny(name, device, threads, compute):
    import transformers
    hf_id, rev = MODEL[name]
    tok = transformers.AutoTokenizer.from_pretrained(hf_id, revision=rev)
    size = {"gemma-3-270m": "270m", "gemma-3-1b-it": "1B"}[name]
    stop = [tok.eos_token_id]
    if name.endswith("-it"):
        stop.append(106)  # <end_of_turn>
    if a.task == "translate":
        stop = STOP

    def gen(prompts, max_new):
        out, ntok, secs = [], 0, 0.0
        cmd = [HERE / "tiny-gemma/build/bench", HERE / f"models/tiny-{name}.bin", size,
               str(max_new), *map(str, stop)]
        for prompt in prompts:
            result = subprocess.run(cmd, input=" ".join(map(str, tok.encode(prompt))),
                                    text=True, stdout=subprocess.PIPE, check=True)
            *tokens, elapsed = result.stdout.split()
            out.append(tok.decode(list(map(int, tokens)), skip_special_tokens=True))
            ntok += len(tokens)
            secs += float(elapsed)
        return out, ntok, secs
    return gen


BACKENDS = {"tiny-gemma": tiny, "cpp": cpp, "hf": hf, "ct2": ct2}


def base(b):
    return b.split("@")[0]  # "ct2@4.9.3": CTranslate2, expected to be installed at that version


# cpp "fp16" = ggml f16 weights, "int8" = q8_0; hf int8 = torch dynamic quantization, CPU only
COMPUTE = {"cpu": {"tiny-gemma": ["int8"], "cpp": ["fp16", "int8"], "hf": ["fp32", "int8"], "ct2": ["fp32", "int8"]},
           "cuda": {"cpp": ["fp16", "int8"], "hf": ["fp16"], "ct2": ["fp16", "int8"]},
           "mps": {"hf": ["fp16"]}}  # Apple GPU: PyTorch only


def available(b, device):
    if b == "tiny-gemma":
        return device == "cpu" and platform.machine().lower() in ("x86_64", "amd64")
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
    if b == "ct2":
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    return any(list(HERE.glob(f"llama.cpp/build/**/libggml-{g}*")) for g in ("cuda", "hip", "vulkan"))  # cpp: built with a GPU backend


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
ap.add_argument("--models", default="gemma-3-270m,gemma-3-1b-it")
ap.add_argument("--compute", default="all", help="all = every compute type each engine supports, or e.g. int8")
ap.add_argument("--task", default="squad", choices=["squad", "translate"], help="squad: short answers (F1); translate: long generations, WMT24++ en->es_MX (BLEU)")
ap.add_argument("--prompts", type=int, help="SQuAD prompts / WMT segments (default 20 / 50)")
ap.add_argument("--max-new", type=int, help="max generated tokens per prompt (default 64 / 256)")
ap.add_argument("--device", default="all", choices=["all", "cpu", "cuda", "mps"], help="all = every device available")
ap.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 2))
ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()
a.prompts = a.prompts or {"squad": 20, "translate": 50}[a.task]
a.max_new = a.max_new or {"squad": 64, "translate": 256}[a.task]
METRIC = {"squad": "F1", "translate": "BLEU"}[a.task]

out_dir = HERE / "results" / ("translate" if a.task == "translate" else "")  # the SQuAD results stay in results/
out_dir.mkdir(parents=True, exist_ok=True)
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
rows = [tuple(r) + (None,) * (12 - len(r)) for r in prev.get("rows", [])]  # older files have no avg_tokens
avg_tokens = lambda v: "" if v is None else f"{v:.1f}"


def threads_for(b):
    return 1 if b == "tiny-gemma" else a.threads


done = {(r[0], r[1], r[3], r[2], r[11] or a.threads) for r in rows}
plan = [p for p in plan if (*p, threads_for(p[3])) not in done]
# row: (device, compute, engine, model, avg_s, std_s, tokens/s, f1, rss_mb, rss_std_mb, avg_tokens, threads)


def wins(r, i, n):
    """Is r the best of its peers on column i? Peers: same device, compute type, thread count and model (at least 2 needed); higher is better for tokens/s and F1, lower for time."""
    ps = [x for x in rows if (x[0], x[1], x[3], x[11]) == (r[0], r[1], r[3], r[11])]
    return len(ps) > 1 and round(r[i], n) == (max if i in (6, 7) else min)(round(x[i], n) for x in ps)


def report():
    vers = {"transformers": version("transformers"), "torch": version("torch"), "llama.cpp": sh(f"{llama_completion()} --version 2>&1 | grep -m1 -i version") or "unknown"}
    vers = {**prev.get("versions", {}), **vers}
    for b in a.backends.split(","):
        if b == "tiny-gemma":
            vers[b] = sh("git -C tiny-gemma rev-parse HEAD")
        if base(b) == "ct2":
            tag = b.split("@")[1] if "@" in b else ""
            vers["ctranslate2" + (f"@{tag}" if tag and not tag[0].isdigit() else "")] = version("ctranslate2")
    counts = {r[11] for r in rows}
    (out_dir / "results.json").write_text(json.dumps({
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "hardware": hw, "versions": vers,
        "settings": {"task": a.task, "threads": next(iter(counts)) if len(counts) == 1 else None, "runs": a.runs, "prompts": a.prompts, "max_new": a.max_new},
        "columns": ["device", "compute", "engine", "model", "avg_s", "std_s", "tokens_per_s", METRIC.lower(), "rss_mb", "rss_std_mb", "avg_tokens", "threads"], "rows": rows}, indent=1))
    NAMES = {"tiny-gemma": "tiny-gemma", "cpp": "llama.cpp", "hf": "HF transformers", "ct2": "CTranslate2"}
    name = lambda e: f"{NAMES[base(e)]} {e.split('@')[1]}" if "@" in e else NAMES[e]
    sections = ""
    for device in dict.fromkeys(r[0] for r in rows):
        for group in ("int8", "float"):
            rs = [r for r in rows if r[0] == device and (r[1] == "int8") == (group == "int8")]
            if not rs:
                continue
            body = ""
            for m in dict.fromkeys(r[3] for r in rs):
                grp = [r for r in rs if r[3] == m]
                td = lambda r, i, n: f"<td class={'acc' if i == 7 else 'win'}>{r[i]:.{n}f}</td>" if wins(r, i, n) else f"<td>{r[i]:.{n}f}</td>"
                for k, r in enumerate(grp):
                    head = f"<th rowspan={len(grp)}>{m}</th>" if k == 0 else ""
                    body += f"<tr>{head}<th>{name(r[2])}</th><td>{r[1]}</td><td>{'' if r[11] is None else r[11]}</td>{td(r, 6, 1)}<td>{avg_tokens(r[10])}</td>{td(r, 4, 2)}<td>{r[5]:.2f}</td>{td(r, 7, 1)}<td>{r[8]:.0f}</td><td>{r[9]:.0f}</td></tr>"
            sections += f"<h2>{device} / {group}</h2><table><tr><th>model</th><th>engine</th><th>compute</th><th>threads</th><th>tokens/s</th><th>avg tokens</th><th>avg time s</th><th>std s</th><th>{METRIC}</th><th>RSS MB</th><th>RSS std MB</th></tr>{body}</table>"
    (out_dir / "results.html").write_text(f"""<!doctype html><meta charset=utf-8><title>Gemma benchmark ({a.task})</title>
    <meta name=color-scheme content='light dark'><style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse;margin-bottom:2em}}td,th{{border:1px solid #ccc;padding:4px 10px;text-align:right}}td.win{{background:rgba(46,160,67,.35)}}td.acc{{background:rgba(88,166,255,.35)}}</style>
    <h1>Gemma benchmark: {a.task}</h1><p>{html.escape(f"{hw['cpu']} ({hw['cores']} cores), GPU: {', '.join(hw['gpu']) or 'none'}, {hw['os']}")}<br>
    runs={a.runs} prompts={a.prompts} max new tokens={a.max_new}</p>{sections}""")


import transformers
data = {}
for model in a.models.split(","):
    hf_id, rev = MODEL[model]
    data[model] = squad(a.prompts, transformers.AutoTokenizer.from_pretrained(hf_id, revision=rev)) if a.task == "squad" else wmt(a.prompts)
total = len(rows) + len(plan)
for device, compute, model, b in plan:
    print(f"loading {b} {model} {compute} on {device}...", flush=True)
    threads = threads_for(b)
    run = BACKENDS[base(b)](model, device, threads, compute)
    prompts = [p for p, _ in data[model]]
    run(prompts[:2], a.max_new)  # warm-up
    runs, mems = zip(*[with_rss(lambda: run(prompts, a.max_new), base(b) in ("cpp", "tiny-gemma")) for _ in range(a.runs)])
    times = [t for _, _, t in runs]
    avg, std = statistics.mean(times), (statistics.stdev(times) if len(times) > 1 else 0.0)
    texts, ntok, _ = runs[0]
    score = 100 * statistics.mean(f1(t, g) for t, (_, g) in zip(texts, data[model])) if a.task == "squad" else bleu(texts, [g for _, g in data[model]])
    suffix = "-1t" if threads == 1 else ""
    (out_dir / f"{device}-{compute}-{b}-{model}{suffix}.txt").write_text("\n".join(t.strip().replace("\n", " ") for t in texts) + "\n", encoding="utf-8")
    rss, rss_std = statistics.mean(mems), (statistics.stdev(mems) if len(mems) > 1 else 0.0)
    rows.append((device, compute, b, model, avg, std, ntok / avg, score, rss, rss_std, ntok / len(prompts), threads))  # avg_tokens: generated tokens per prompt, since tokens/s depends on it
    print(f"[{len(rows)}/{total}] {device} {compute} {b} {model}: {avg:.2f}±{std:.2f}s {rows[-1][6]:.1f} tok/s {METRIC} {score:.1f} RSS {rss:.0f}±{rss_std:.0f}MB", flush=True)
    del run
    gc.collect()
    report()

report()
print("\nwrote", out_dir / "results.json", out_dir / "results.html")
