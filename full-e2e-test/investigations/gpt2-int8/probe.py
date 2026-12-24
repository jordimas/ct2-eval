"""gpt2 int8: how much does each compute type degrade per-token log-likelihood vs HF?

Usage: probe.py MODELDIR_FLOAT32 [more model dirs...]
Scores the same SQuAD-style prompts with HF (float32) and with CT2 under several
compute types, reporting mean NLL and the top-1 next-token agreement.
"""
import sys, numpy as np, torch, ctranslate2
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
hf = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float32).eval()
ds = load_dataset("rajpurkar/squad", split="validation[:12]")
texts = [f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}" for r in ds]
ids = [tok.encode(t)[:400] for t in texts]

hf_nll, hf_top = [], []
with torch.no_grad():
    for x in ids:
        lg = hf(torch.tensor([x])).logits[0, :-1]
        lp = torch.log_softmax(lg, -1)
        hf_nll.append(-lp[range(len(x) - 1), torch.tensor(x[1:])].numpy())
        hf_top.append(lg.argmax(-1).numpy())
print(f"HF float32: mean NLL {np.concatenate(hf_nll).mean():.4f}")

for d in sys.argv[1:]:
    for ct in ["float32", "int8", "int8_float32", "int16"]:
        try:
            g = ctranslate2.Generator(d, device="cpu", compute_type=ct, intra_threads=2)
        except Exception as e:
            print(f"{d} {ct}: cannot load ({str(e)[:60]})"); continue
        toks = [tok.convert_ids_to_tokens(x) for x in ids]
        res = g.score_batch(toks, max_batch_size=4)
        nll = np.concatenate([-np.array(r.log_probs) for r in res])
        ref = np.concatenate(hf_nll)
        n = min(len(nll), len(ref))
        print(f"{d.split('/')[-1]:14} {ct:13} mean NLL {nll.mean():8.4f}  |dNLL| {np.abs(nll[:n]-ref[:n]).mean():.4f}")
