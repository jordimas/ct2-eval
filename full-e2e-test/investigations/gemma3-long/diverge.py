"""Where does CT2 gemma3 diverge from HF float32 on long prompts?

For each prompt length and compute config: index of the first generated token that
differs from the HF float32 greedy continuation (64 = identical), averaged over docs.
usage: python diverge.py [--docs 3] [--lengths 256,512,1024,2048]
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import torch  # before ctranslate2 on ROCm
import ctranslate2
import tasks
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=int, default=3)
ap.add_argument("--lengths", default="256,512,1024,2048")
ap.add_argument("--configs", default="cpu:float32,cuda:float32,cuda:bfloat16,cuda:float16,cuda:int8_float16,cpu:int8")
a = ap.parse_args()
cfg = dict(hf="google/gemma-3-1b-pt")
tok = tasks._tok(cfg)
hf = AutoModelForCausalLM.from_pretrained(cfg["hf"], dtype=torch.float32).to("cuda").eval()
models = {}
def get(dev, q):
    if (dev, q) not in models:
        d = ROOT / "run" / f"gemma3-{q if q != 'int8' else 'int8_float16'}"
        if not d.exists():
            d = ROOT / "run" / f"gemma3-{q}"
        models[(dev, q)] = ctranslate2.Generator(str(d), device=dev, intra_threads=8)
    return models[(dev, q)]

out = {}
for L in map(int, a.lengths.split(",")):
    data = tasks.lm_long_load(dict(cfg, prompt_tokens=L), a.docs)["ids"]
    refs = []
    for ids in data:
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            y = hf.generate(x, do_sample=False, max_new_tokens=64, pad_token_id=tok.eos_token_id)
        refs.append(y[0, x.shape[1]:].tolist())
    for c in a.configs.split(","):
        dev, q = c.split(":")
        g = get(dev, q if q != "int8" else "int8_float16")
        firsts = []
        for ids, ref in zip(data, refs):
            r = g.generate_batch([tok.convert_ids_to_tokens(ids)], max_length=64, sampling_topk=1,
                                 include_prompt_in_result=False, max_batch_size=1)[0].sequences_ids[0]
            n = next((i for i, (u, v) in enumerate(zip(r, ref)) if u != v), min(len(r), len(ref)))
            firsts.append(n)
        out[f"{L}/{c}"] = firsts
        print(f"len={L:5d} {c:22s} first-diff per doc={firsts}", flush=True)
json.dump(out, open(HERE / "diverge.json", "w"), indent=1)
