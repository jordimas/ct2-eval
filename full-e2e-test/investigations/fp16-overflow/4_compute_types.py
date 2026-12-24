import sys, numpy as np, ctranslate2
sys.path.insert(0, ".")
import tasks, models
for name, weights in (("gptneox", "float32"), ("pegasus", "float32")):
    cfg = models.MODELS[name]; task = tasks.TASKS[cfg["task"]]
    scorer, _ = tasks.METRICS[cfg["metric"]]
    data = task["load"](cfg, 20)
    d = f"run/{name}-{weights}"
    for dev, ct in (("cuda", "float16"), ("cuda", "bfloat16"), ("cuda", "float32")):
        for holder, names in ((ctranslate2, ["Translator", "Generator"]),):
            for n in names:
                orig = getattr(holder, "_orig_" + n, None) or getattr(holder, n)
                setattr(holder, "_orig_" + n, orig)
                setattr(holder, n, lambda *a, _o=orig, **k: _o(*a, **{**k, "compute_type": ct}))
        out = task["ct2"](d, cfg, data, dev, 2)()
        print(f"{name:8} {dev} {ct:9} {cfg['metric']}={scorer(out, data, None):.2f}", flush=True)
