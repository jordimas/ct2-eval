"""Is the lm_head damage from its weights or from its (final hidden state) activations?"""
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
m = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
ds = load_dataset("rajpurkar/squad", split="validation[:12]")
ids = [tok.encode(f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}")[:400] for r in ds]
def q8(x, dim):
    s = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / 127
    return (x / s).round().clamp(-127, 127) * s
W = m.lm_head.weight.data.clone()
def nll():
    out = []
    with torch.no_grad():
        for x in ids:
            lp = torch.log_softmax(m(torch.tensor([x])).logits[0, :-1], -1)
            out.append(-lp[range(len(x) - 1), torch.tensor(x[1:])].numpy())
    return np.concatenate(out).mean()
h = m.lm_head
f = h.forward
print(f"float            {nll():.4f}")
h.forward = lambda x: x @ q8(W, 1).T
print(f"weights only     {nll():.4f}   (per-vocab-row scale)")
h.forward = lambda x: q8(x, -1) @ W.T
print(f"activations only {nll():.4f}   (per-token scale)")
# outliers in the final hidden state
acts = []
h.forward = lambda x: (acts.append(x[0].abs().max(-1).values.mean().item()), x[0].abs().median().item(), x @ W.T)[-1]
with torch.no_grad():
    hid = []
    h.forward = lambda x: (hid.append(x.detach()), x @ W.T)[1]
    m(torch.tensor([ids[0]]))
x = hid[0][0]
print(f"final hidden state: max|x| {x.abs().max():.1f}, median|x| {x.abs().median():.3f}, ratio {x.abs().max()/x.abs().median():.0f}")
print("top-3 channels by mean |x|:", x.abs().mean(0).topk(3).indices.tolist(), x.abs().mean(0).topk(3).values.tolist())
