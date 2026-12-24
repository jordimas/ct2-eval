"""Where do Gemma 3 activations leave the float16 range?  (HF, float32 run with hooks)

Records max|x| of every decoder-layer sub-module output on a long prompt, lists values
above 65504 (float16 max), then repeats in real float16 and reports the first non-finite module.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import tasks
from transformers import AutoModelForCausalLM

L = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
cfg = dict(hf="google/gemma-3-1b-pt", prompt_tokens=L)
tok = tasks._tok(cfg)
ids = tasks.lm_long_load(cfg, 1)["ids"][0]
FP16 = torch.finfo(torch.float16).max

def run(dtype):
    m = AutoModelForCausalLM.from_pretrained(cfg["hf"], dtype=dtype).to("cuda").eval()
    rows, first_bad = [], []
    def hook(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o = o.float()
            bad = not torch.isfinite(o).all().item()
            mx = o.abs()[torch.isfinite(o)].max().item() if torch.isfinite(o).any() else float("nan")
            rows.append((name, mx, bad))
            if bad and not first_bad:
                first_bad.append(name)
        return f
    hs = []
    for n, mod in m.named_modules():
        leaf = n.split(".")[-1]
        if leaf in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm",
                    "pre_feedforward_layernorm", "post_feedforward_layernorm", "q_proj", "k_proj",
                    "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj") or n.endswith(tuple(f"layers.{i}" for i in range(64))):
            hs.append(mod.register_forward_hook(hook(n)))
    # down_proj *input* (act(gate)*up) is the usual fp16 killer
    for n, mod in m.named_modules():
        if n.endswith("down_proj"):
            hs.append(mod.register_forward_pre_hook(
                lambda mod, inp, n=n: rows.append((n + ".INPUT", inp[0].float().abs().max().item(), False))))
    with torch.no_grad():
        m.generate(torch.tensor([ids], device="cuda"), do_sample=False, max_new_tokens=1, pad_token_id=tok.eos_token_id)
    return rows, first_bad

rows, _ = run(torch.float32)
print(f"== float32 run, prompt {len(ids)} tokens: modules with max|x| > 0.5*fp16max ({FP16/2:.0f})")
for n, mx, _ in sorted(rows, key=lambda r: -r[1])[:25]:
    print(f"  {mx:12.1f} {'OVER' if mx > FP16 else '    '} {n}")
over = [r for r in rows if r[1] > FP16]
print(f"{len(over)} module outputs exceed {FP16:.0f}")
resid = {n: mx for n, mx, _ in rows if n.startswith("model.layers.") and n.count(".") == 2}
print("residual (layer output) max by layer:", {k.split('.')[-1]: round(v) for k, v in resid.items()})

rows16, first = run(torch.float16)
print("== float16 run: first non-finite module:", first[0] if first else None)
print("   non-finite modules:", sum(1 for r in rows16 if r[2]))
