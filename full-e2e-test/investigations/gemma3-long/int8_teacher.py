"""Teacher-forced (top-1 agreement) quality of Gemma 3 under CT2 compute types (no greedy-divergence brittleness).

Prompt + HF float32 greedy continuation (64 tokens) is scored by CT2 `score_batch`. Per config:
mean NLL of the HF continuation (HF float32 is the reference) and its delta, over docs x lengths.
The int8 weights are the SAME file for every int8_* compute type, so only compute precision changes.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch, ctranslate2, tasks
from transformers import AutoModelForCausalLM

DOCS, LENS = 3, [256, 2048]
cfg = dict(hf="google/gemma-3-1b-pt")
tok = tasks._tok(cfg)
hf = AutoModelForCausalLM.from_pretrained(cfg["hf"], dtype=torch.float32).to("cuda").eval()
CONFIGS = [  # (device, weights dir, compute_type)
    ("cuda", "float32", "float32"), ("cuda", "float32", "bfloat16"), ("cuda", "float32", "float16"),
    ("cuda", "int8_float16", "int8_float32"), ("cuda", "int8_float16", "int8_bfloat16"),
    ("cuda", "int8_float16", "int8_float16"), ("cpu", "int8_float16", "int8_float32"),
]
gens = {c: ctranslate2.Generator(str(ROOT / "run" / f"gemma3-{c[1]}"), device=c[0],
                                 compute_type=c[2], intra_threads=8) for c in CONFIGS}
res = {}
def stepwise(g, ids, cont):
    """teacher forcing through generate_batch (score_batch is wrong above the 512 window, see score_vs_generate.py):
    for each position feed prompt+cont[:k], take the top-1 token and its log-prob."""
    top, lp = [], []
    for k in range(64):
        r = g.generate_batch([tok.convert_ids_to_tokens(ids + cont[:k])], max_length=1, sampling_topk=1,
                             include_prompt_in_result=False, return_scores=True, max_batch_size=1)[0]
        top.append(r.sequences_ids[0][0]); lp.append(r.scores[0])
    return np.array(top), np.array(lp)
for L in LENS:
    data = tasks.lm_long_load(dict(cfg, prompt_tokens=L), DOCS)["ids"]
    for d, ids in enumerate(data):
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            full = hf.generate(x, do_sample=False, max_new_tokens=64, pad_token_id=tok.eos_token_id)
            lg = hf(full).logits[0].float().log_softmax(-1)
        cont = full[0, len(ids):].tolist()
        ref_lp = np.array([lg[len(ids) - 1 + i].max().item() for i in range(64)])
        for c, g in gens.items():
            top, lp = stepwise(g, ids, cont)
            res.setdefault((L, c), []).append((float((top == np.array(cont)).mean() * 100),
                                               float(np.abs(lp - ref_lp).mean())))
    print(f"len {L} done", flush=True)

print("teacher-forced vs HF float32: top-1 agreement % | mean |logprob(top1) - HF|  (docs=%d x 64 positions)" % DOCS)
print(f"{'config':46s}" + "".join(f"{L:>22d}" for L in LENS))
for c in CONFIGS:
    cells = []
    for L in LENS:
        v = np.array(res[(L, c)])
        cells.append(f"{v[:,0].mean():6.1f}% | {v[:,1].mean():.4f}" if np.isfinite(v).all() else "nan/inf")
    print(f"{c[0] + ' ' + c[2] + ' (weights ' + c[1] + ')':46s}" + "".join(f"{x:>22s}" for x in cells))
json.dump({f"{k[0]}/{k[1]}": v for k, v in res.items()}, open(Path(__file__).parent / "int8_teacher.json", "w"), default=str, indent=1)
