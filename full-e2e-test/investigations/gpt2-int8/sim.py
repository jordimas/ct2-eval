"""Simulate CT2's int8 scheme in HF to find which gpt2 layers cause the quality loss.

Per-output-row symmetric int8 weights + per-token dynamic symmetric int8 activations,
enabled for one module family at a time.
"""
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.pytorch_utils import Conv1D

tok = AutoTokenizer.from_pretrained("gpt2")
m = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
ds = load_dataset("rajpurkar/squad", split="validation[:12]")
ids = [tok.encode(f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}")[:400] for r in ds]

def q8(x, dim):  # symmetric int8 round-trip along `dim`
    s = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / 127
    return (x / s).round().clamp(-127, 127) * s

def qlinear(x, w, b):  # w: (in, out) as in Conv1D
    return q8(x, -1) @ q8(w, 0) + (b if b is not None else 0)

orig = {}
def patch(mod, quant):
    if mod not in orig:
        orig[mod] = mod.forward
    if isinstance(mod, Conv1D):
        mod.forward = (lambda x, mod=mod: qlinear(x, mod.weight, mod.bias)) if quant else orig[mod]
    else:  # lm_head: Linear (out, in)
        mod.forward = (lambda x, mod=mod: q8(x, -1) @ q8(mod.weight, 1).T) if quant else orig[mod]

def nll():
    out = []
    with torch.no_grad():
        for x in ids:
            lp = torch.log_softmax(m(torch.tensor([x])).logits[0, :-1], -1)
            out.append(-lp[range(len(x) - 1), torch.tensor(x[1:])].numpy())
    return np.concatenate(out).mean()

groups = {
  "attn.c_attn (qkv)": lambda n: n.endswith("attn.c_attn"),
  "attn.c_proj":       lambda n: n.endswith("attn.c_proj"),
  "mlp.c_fc":          lambda n: n.endswith("mlp.c_fc"),
  "mlp.c_proj":        lambda n: n.endswith("mlp.c_proj"),
  "lm_head (tied wte)": lambda n: n == "lm_head",
}
mods = dict(m.named_modules())
print(f"no quantization        NLL {nll():.4f}")
for name, sel in groups.items():
    for n, mod in mods.items():
        if sel(n): patch(mod, True)
    print(f"only {name:22} NLL {nll():.4f}")
    for n, mod in mods.items():
        if sel(n): patch(mod, False)
for n, mod in mods.items():
    if any(sel(n) for sel in groups.values()): patch(mod, True)
print(f"all of the above       NLL {nll():.4f}")
# per-layer view of mlp.c_proj (usual outlier suspect)
for i in range(12):
    patch(mods[f"transformer.h.{i}.mlp.c_proj"], False)
    print(f"  all quantized except h.{i}.mlp.c_proj: NLL {nll():.4f}")
    patch(mods[f"transformer.h.{i}.mlp.c_proj"], True)
# everything quantized EXCEPT the output projection
for n, mod in mods.items():
    if n == "lm_head": patch(mod, False)
print(f"all quantized except lm_head: NLL {nll():.4f}")
