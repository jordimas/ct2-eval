"""Markdown summary of results/results.json for $GITHUB_STEP_SUMMARY: engines side by side per device and compute group."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252; python -I ignores PYTHONUTF8
from pathlib import Path

NAMES = {"openvino": "OpenVINO GenAI", "ort": "ONNX Runtime", "cpp": "whisper.cpp", "hf": "HF transformers", "ct2": "CTranslate2", "sherpa": "sherpa-onnx", "ct2new": "CTranslate2 (new)"}
name = lambda e: f"CTranslate2 {e.split('@')[1]}" if "@" in e else NAMES[e]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results/results.json"))
def winners(rs):
    """Per beam size: fastest (lowest mean RTF) and most accurate (lowest mean WER) engine, over the models every engine at that beam has."""
    out = []
    for beam in dict.fromkeys(r["beam"] for r in rs):
        rb = [r for r in rs if r["beam"] == beam]
        engines = list(dict.fromkeys(r["backend"] for r in rb))
        models = [m for m in dict.fromkeys(r["model"] for r in rb) if all(any((r["backend"], r["model"]) == (e, m) for r in rb) for e in engines)]
        if len(engines) < 2 or not models:
            continue

        def best(f, n):
            v = {e: round(sum(r[f] for r in rb if r["backend"] == e and r["model"] in models) / len(models), n) for e in engines}
            top = [e for e in engines if v[e] == min(v.values())]
            return f"all engines tied ({v[top[0]]:.{n}f})" if len(top) == len(engines) else ", ".join(f"{name(e)} ({v[e]:.{n}f})" for e in top)
        out.append(f"- **Beam {beam}** (mean over {', '.join(models)})\n  - 🟩 Fastest, mean RTF: {best('rtf', 3)}\n  - 🟦 Most accurate, mean WER %: {best('wer_pct', 2)}")
    return ("\n**Winner**\n\n" + "\n".join(out) + "\n") if out else ""


hw = d["hardware"]
print(f"## Whisper benchmark\n\n{hw['cpu']} ({hw['cores']} cores, {hw['ram_gb']} GB), GPU: {', '.join(hw['gpu']) or 'none'}  \n"
      f"{json.dumps(d['software'])}\n")
rows = [{**r, "mean_s": r.get("mean_s", r.get("median_s"))} for r in d["results"]]  # older files have median_s

def f(r, k, n):
    """Mark the lowest of its peers (same device, compute type, model, beam and language; at least 2 needed): blue for WER, green for time; memory (RSS) is informational, never a winner."""
    ps = [x for x in rows if x.get(k) is not None and (x["device"], x["compute"], x["model"], x["beam"], x["lang"]) == (r["device"], r["compute"], r["model"], r["beam"], r["lang"])]
    return f"{'🟦' if k == 'wer_pct' else '🟩'} {r[k]:.{n}f}" if len(ps) > 1 and round(r[k], n) == min(round(x[k], n) for x in ps) else f"{r[k]:.{n}f}"


for dev, group, beam in dict.fromkeys((r["device"], "int8" if r["compute"] == "int8" else "float", r["beam"]) for r in rows):  # one table per device, compute class and beam size (sherpa-onnx is greedy-only: beam 1)
    rs = [r for r in rows if r["device"] == dev and (r["compute"] == "int8") == (group == "int8") and r["beam"] == beam]
    if not rs:
        continue
    print(f"### {dev} / {group} / beam {beam}\n")
    print("| model | beam | engine | compute | threads | WER % | avg time s | std s | RTF | RSS MB | RSS std MB |\n|---|---|---|---|--:|--:|--:|--:|--:|--:|--:|")
    for m, b, l in dict.fromkeys((r["model"], r["beam"], r["lang"]) for r in rs):
        grp = [r for r in rs if (r["model"], r["beam"], r["lang"]) == (m, b, l)]
        mem = lambda r: " | " if r.get("rss_mb") is None else f"{r['rss_mb']:.0f} | {r['rss_std_mb']:.0f}"  # older results.json have no memory
        for r in grp:
            print(f"| {m} | {b} | {name(r['backend'])} | {r['compute']} | {r.get('threads') or ''} | {f(r, 'wer_pct', 2)} | {f(r, 'mean_s', 2)} | {'' if r.get('std_s') is None else format(r['std_s'], '.2f')} | {f(r, 'rtf', 3)} | {mem(r)} |")
    print(winners(rs))
    print()
