"""Alternate baseline and candidate, each in a fresh process, and print the medians."""
import json, os, statistics, subprocess, sys

root = os.getcwd()
ROUNDS = 3


def measure(build, model, workload, threads, extra=None):
    lib = f"{root}/install-{build}/lib"
    env = {**os.environ, "LD_LIBRARY_PATH": lib, "DYLD_LIBRARY_PATH": lib, **(extra or {})}
    r = subprocess.run([sys.executable, "investigations/arm-int8/ab.py", model, workload, str(threads)], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


print("| model | workload | threads | decode base | decode new | change | prefill base | prefill new | RSS base MB | RSS new MB | same output | reload ok |")
print("|" + "---|" * 12, flush=True)
cases = [("1b", "greedy", 1), ("1b", "greedy", 2), ("1b", "greedy", 4), ("1b", "batch8", 2), ("1b", "beam4", 2), ("270m", "greedy", 2)]
for model, workload, threads in cases:
    res = {"baseline": [], "candidate": []}
    for _ in range(ROUNDS):
        for build in res:
            res[build].append(measure(build, f"model-{model}", workload, threads))
    b, c = res["baseline"], res["candidate"]
    med = lambda rs, k: statistics.median(r[k] for r in rs)
    same = len({r["output"] for r in b + c}) == 1
    reload_ok = all(r["reload_ok"] for r in b + c)
    print(f"| {model} | {workload} | {threads} | {med(b, 'decode'):.2f} | {med(c, 'decode'):.2f} | {med(c, 'decode') / med(b, 'decode') - 1:+.0%} "
          f"| {med(b, 'prefill'):.0f} | {med(c, 'prefill'):.0f} | {med(b, 'rss_mb'):.0f} | {med(c, 'rss_mb'):.0f} | {same} | {reload_ok} |", flush=True)

print("\n| cache budget MB (1b, greedy, 2 threads) | decode tok/s | RSS MB |\n|---|---|---|")
for budget in (0, 256, 512, 4096):
    r = measure("candidate", "model-1b", "greedy", 2, {"CT2_RUY_WEIGHT_CACHE_MB": str(budget)})
    print(f"| {budget} | {r['decode']:.2f} | {r['rss_mb']:.0f} |", flush=True)
