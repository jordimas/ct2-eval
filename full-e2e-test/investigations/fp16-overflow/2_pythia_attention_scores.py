import torch
import transformers.models.gpt_neox.modeling_gpt_neox as mn
from transformers import AutoTokenizer, AutoModelForCausalLM
name = "EleutherAI/pythia-160m"
tok = AutoTokenizer.from_pretrained(name)
ids = tok("The quick brown fox jumps over the lazy dog.", add_special_tokens=False)["input_ids"]
m = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager", dtype=torch.float32).eval()
rec = []
orig = mn.apply_rotary_pos_emb
def wrap(q, k, *a, **kw):
    out = orig(q, k, *a, **kw)
    rec.append(out)
    return out
mn.apply_rotary_pos_emb = wrap
with torch.no_grad():
    m(torch.tensor([ids]))
print("layer  max|q.k| raw (unscaled)   max|q.k|/sqrt(d)   fp16 max=65504")
d = m.config.hidden_size // m.config.num_attention_heads
for i, (q, k) in enumerate(rec):
    s = (q.float() @ k.float().transpose(-1, -2))
    raw = float(s.abs().max())
    flag = "   <-- raw > fp16 max" if raw > 65504 else ""
    print(f"  {i:2}   {raw:14.0f}   {raw / d**0.5:14.0f}   qmax={float(q.abs().max()):6.1f} kmax={float(k.abs().max()):6.1f}{flag}")
