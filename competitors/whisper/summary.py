"""Markdown summary of results/results.json for $GITHUB_STEP_SUMMARY: engines side by side per device and compute group."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252; python -I ignores PYTHONUTF8
from pathlib import Path

NAMES = {"cpp": "whisper.cpp", "hf": "HF transformers", "ct2": "CTranslate2", "sherpa": "sherpa-onnx", "ct2new": "CTranslate2 (new)"}
name = lambda e: f"CTranslate2 {e.split('@')[1]}" if "@" in e else NAMES[e]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results/results.json"))
hw = d["hardware"]
print(f"## Whisper benchmark\n\n{hw['cpu']} ({hw['cores']} cores, {hw['ram_gb']} GB), GPU: {', '.join(hw['gpu']) or 'none'}  \n"
      f"{json.dumps(d['software'])}\n")
rows = [{**r, "mean_s": r.get("mean_s", r.get("median_s"))} for r in d["results"]]  # older files have median_s
for dev in dict.fromkeys(r["device"] for r in rows):
    for group in ("int8", "float"):
        rs = [r for r in rows if r["device"] == dev and (r["compute"] == "int8") == (group == "int8")]
        if not rs:
            continue
        print(f"### {dev} / {group}\n")
        print("| model | beam | engine | compute | WER % | avg time s | std s | RTF |\n|---|---|---|---|--:|--:|--:|--:|")
        for m, b, l in dict.fromkeys((r["model"], r["beam"], r["lang"]) for r in rs):
            grp = [r for r in rs if (r["model"], r["beam"], r["lang"]) == (m, b, l)]
            best = {k: min(round(r[k], 3) for r in grp) for k in ("wer_pct", "mean_s", "rtf")}
            f = lambda r, k, n: f"✅ {r[k]:.{n}f}" if round(r[k], 3) == best[k] else f"{r[k]:.{n}f}"
            for r in grp:
                print(f"| {m} | {b} | {name(r['backend'])} | {r['compute']} | {f(r, 'wer_pct', 2)} | {f(r, 'mean_s', 2)} | {'' if r.get('std_s') is None else format(r['std_s'], '.2f')} | {f(r, 'rtf', 3)} |")
        print()
