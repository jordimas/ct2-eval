"""Markdown summary of results/results.json for $GITHUB_STEP_SUMMARY: engines side by side per device and compute group."""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

NAMES = {"tiny-gemma": "tiny-gemma", "cpp": "llama.cpp", "hf": "HF transformers", "ct2": "CTranslate2"}
name = lambda e: f"CTranslate2 {e.split('@')[1]}" if "@" in e else NAMES[e]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results/results.json"))
rows = [dict(zip(d["columns"], r)) for r in d["rows"]]
hw = d["hardware"]
M = "bleu" if "bleu" in d["columns"] else "f1"  # translate task: BLEU, squad task: F1
print(f"## Gemma benchmark ({d['settings'].get('task', 'squad')})\n\n{hw['cpu']} ({hw['cores']} cores), GPU: {', '.join(hw['gpu']) or 'none'}  \n{json.dumps(d['versions'])}\n")

def f(r, k, n):
    """Mark the best of its peers (same device, compute type, thread count and model; at least 2 needed): blue for accuracy, green for time and speed; memory (RSS) is informational, never a winner."""
    ps = [x for x in rows if (x["device"], x["compute"], x["model"], x.get("threads")) == (r["device"], r["compute"], r["model"], r.get("threads"))]
    best = (max if k in ("tokens_per_s", M) else min)(round(x[k], n) for x in ps)
    return f"{'🟦' if k == M else '🟩'} {r[k]:.{n}f}" if len(ps) > 1 and round(r[k], n) == best else f"{r[k]:.{n}f}"


for dev in dict.fromkeys(r["device"] for r in rows):
    for group in ("int8", "float"):
        rs = [r for r in rows if r["device"] == dev and (r["compute"] == "int8") == (group == "int8")]
        if not rs:
            continue
        print(f"### {dev} / {group}\n\n| model | engine | compute | threads | tokens/s | avg tokens | avg time s | std s | {M.upper()} | RSS MB | RSS std MB |\n|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|")
        for m in dict.fromkeys(r["model"] for r in rs):
            grp = [r for r in rs if r["model"] == m]
            for r in grp:
                print(f"| {m} | {name(r['engine'])} | {r['compute']} | {r.get('threads') or ''} | {f(r, 'tokens_per_s', 1)} | {'' if r.get('avg_tokens') is None else format(r['avg_tokens'], '.1f')} | {f(r, 'avg_s', 2)} | {r['std_s']:.2f} | {f(r, M, 1)} | {r['rss_mb']:.0f} | {r['rss_std_mb']:.0f} |")
        print()
