"""Alternate the variants, each in a fresh process, and print the medians.

base: master. flip: transposed products, no cache (unchanged Ruy). stock: transposed and cached in Ruy's fixed
256 MB (unchanged Ruy). pool: transposed and cached in several
Ruy contexts (unchanged Ruy). patched: transposed and cached with the Ruy change (4096 MB budget).
"""
import json, os, statistics, subprocess, sys

root = os.getcwd()
ROUNDS = int(os.environ.get("ROUNDS", "3"))


VARIANTS = {"base": ("baseline", None), "flip": ("stock", "0"), "stock": ("stock", None), "pool": ("pool", None), "patched": ("patched", None)}


def measure(variant, model, workload, threads):
    build, budget = VARIANTS[variant]
    lib = f"{root}/install-{build}/lib"
    env = {**os.environ, "LD_LIBRARY_PATH": lib, "DYLD_LIBRARY_PATH": lib}
    if budget is not None:
        env["CT2_RUY_WEIGHT_CACHE_MB"] = budget
    r = subprocess.run([sys.executable, "investigations/arm-int8/ab.py", model, workload, str(threads)], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


cases = [("1b", "greedy", 1), ("1b", "greedy", 2), ("1b", "greedy", 4), ("1b", "batch8", 2), ("1b", "beam4", 2), ("270m", "greedy", 2)]
results = {}
for model, workload, threads in cases:
    res = {v: [] for v in VARIANTS}
    for i in range(ROUNDS):
        order = list(VARIANTS)
        for v in order[i:] + order[:i]:
            res[v].append(measure(v, f"model-{model}", workload, threads))
    results[(model, workload, threads)] = res
    print(f"done {model} {workload} {threads}: " + " ".join(f"{v}={statistics.median(r['decode'] for r in rs):.2f}" for v, rs in res.items()), file=sys.stderr, flush=True)

for metric, title in [("decode", "Decode tokens/s"), ("prefill", "Prefill tokens/s"), ("rss_mb", "Peak RSS MB")]:
    print(f"\n### {title}\n\n| model | workload | threads | " + " | ".join(VARIANTS) + " |")
    print("|" + "---|" * (3 + len(VARIANTS)))
    for (model, workload, threads), res in results.items():
        meds = [statistics.median(r[metric] for r in res[v]) for v in VARIANTS]
        cells = [f"{meds[0]:.1f}"] + [f"{x:.1f} ({x / meds[0] - 1:+.0%})" for x in meds[1:]]
        print(f"| {model} | {workload} | {threads} | " + " | ".join(cells) + " |")
runs = [r for res in results.values() for rs in res.values() for r in rs]
print("\nSame output across variants in every case:", all(len({r["output"] for rs in res.values() for r in rs}) == 1 for res in results.values()))
print("Same output after unload/reload:", all(r["reload_ok"] for r in runs))
