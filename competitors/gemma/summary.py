"""Markdown summary of results/results.json for $GITHUB_STEP_SUMMARY: engines side by side per device and compute group."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

NAMES = {"cpp": "llama.cpp", "hf": "HF transformers", "ct2": "CTranslate2"}
name = lambda e: f"CTranslate2 {e.split('@')[1]}" if "@" in e else NAMES[e]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results/results.json"))
rows = [dict(zip(d["columns"], r)) for r in d["rows"]]
hw = d["hardware"]
print(f"## Gemma benchmark\n\n{hw['cpu']} ({hw['cores']} cores), GPU: {', '.join(hw['gpu']) or 'none'}  \n{json.dumps(d['versions'])}\n")
for dev in dict.fromkeys(r["device"] for r in rows):
    for group in ("int8", "float"):
        rs = [r for r in rows if r["device"] == dev and (r["compute"] == "int8") == (group == "int8")]
        if not rs:
            continue
        print(f"### {dev} / {group}\n\n| model | engine | compute | tokens/s | avg time s | std s | SQuAD F1 | RSS MB | RSS std MB |\n|---|---|---|--:|--:|--:|--:|--:|--:|")
        for m in dict.fromkeys(r["model"] for r in rs):
            grp = [r for r in rs if r["model"] == m]
            best = {"tokens_per_s": max(round(r["tokens_per_s"], 1) for r in grp), "avg_s": min(round(r["avg_s"], 2) for r in grp), "f1": max(round(r["f1"], 1) for r in grp), "rss_mb": min(round(r["rss_mb"]) for r in grp)}
            f = lambda r, k, n: f"{'🟦' if k == 'f1' else '🟩'} {r[k]:.{n}f}" if round(r[k], n) == best[k] else f"{r[k]:.{n}f}"
            for r in grp:
                print(f"| {m} | {name(r['engine'])} | {r['compute']} | {f(r, 'tokens_per_s', 1)} | {f(r, 'avg_s', 2)} | {r['std_s']:.2f} | {f(r, 'f1', 1)} | {f(r, 'rss_mb', 0)} | {r['rss_std_mb']:.0f} |")
        print()
