"""Simulate CT2's int8 scheme in HF for nn.Linear decoder models (llama/qwen/gemma style).

Per-output-row symmetric int8 weights + per-token dynamic symmetric int8 activations,
enabled for one module family at a time.  Usage: sim_generic.py <hf-id>
"""
import sys
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(8)
name = sys.argv[1]
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
ds = load_dataset("rajpurkar/squad", split="validation[:12]")
ids = [tok.encode(f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}")[:400] for r in ds]

def q8(x, dim):
    s = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / 127
    return (x / s).round().clamp(-127, 127) * s

orig = {}
def patch(mod, quant):
    if mod not in orig:
        orig[mod] = mod.forward
    if quant:
        mod.forward = lambda x, mod=mod: torch.nn.functional.linear(q8(x, -1), q8(mod.weight, 1), mod.bias)
    else:
        mod.forward = orig[mod]

def nll():
    out = []
    with torch.no_grad():
        for x in ids:
            lp = torch.log_softmax(m(torch.tensor([x])).logits[0, :-1], -1)
            out.append(-lp[range(len(x) - 1), torch.tensor(x[1:])].numpy())
    return np.concatenate(out).mean()

groups = {
  "qkv":      lambda n: n.endswith(("q_proj", "k_proj", "v_proj")),
  "attn o":   lambda n: n.endswith("o_proj"),
  "mlp gate/up": lambda n: n.endswith(("gate_proj", "up_proj")),
  "mlp down": lambda n: n.endswith("down_proj"),
  "lm_head":  lambda n: n == "lm_head",
}
mods = {n: x for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)}
tied = m.lm_head.weight.data_ptr() == m.get_input_embeddings().weight.data_ptr()
# final hidden-state outliers (input of lm_head)
cap = []
h = m.lm_head.register_forward_hook(lambda mod, i, o: cap.append(i[0].detach()))
with torch.no_grad():
    for x in ids: m(torch.tensor([x]))
h.remove()
a = torch.cat([c.reshape(-1, c.shape[-1]) for c in cap]).abs()
print(f"MODEL {name} tied={tied} lm_head_in max|x|={a.max():.1f} median={a.median():.3f} ratio={a.max()/a.median():.0f}")
print(f"RES float32 {nll():.4f}")
for g, sel in groups.items():
    for n, mod in mods.items():
        if sel(n): patch(mod, True)
    print(f"RES only {g} {nll():.4f}", flush=True)
    for n, mod in mods.items():
        if sel(n): patch(mod, False)
for n, mod in mods.items():
    if any(sel(n) for sel in groups.values()): patch(mod, True)
print(f"RES all {nll():.4f}", flush=True)
patch(mods["lm_head"], False)
print(f"RES all except lm_head {nll():.4f}")
