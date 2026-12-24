"""score_batch vs generate_batch(return_scores) vs HF forward, same tokens, float32. One doc."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, ctranslate2, tasks
from transformers import AutoModelForCausalLM
cfg = dict(hf="google/gemma-3-1b-pt")
tok = tasks._tok(cfg)
hf = AutoModelForCausalLM.from_pretrained(cfg["hf"], dtype=torch.float32).to("cuda").eval()
g = ctranslate2.Generator(str(ROOT / "run" / "gemma3-float32"), device="cuda")
for L in (256, 512, 1024, 2048):
    ids = tasks.lm_long_load(dict(cfg, prompt_tokens=L), 1)["ids"][0]
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        full = hf.generate(x, do_sample=False, max_new_tokens=64, pad_token_id=tok.eos_token_id)
        lg = hf(full).logits[0].log_softmax(-1)
    cont = full[0, len(ids):].tolist()
    hf_lp = np.array([lg[len(ids) - 1 + i, cont[i]].item() for i in range(64)])
    toks = tok.convert_ids_to_tokens(full[0].tolist())
    sc = np.array(g.score_batch([toks])[0].log_probs)[-64:]
    gen = g.generate_batch([tok.convert_ids_to_tokens(ids)], max_length=64, sampling_topk=1,
                           include_prompt_in_result=False, return_scores=True)[0]
    gen_lp = np.array(gen.scores) if gen.scores else None
    print(f"len {L}: NLL HF {-hf_lp.mean():.4f} | CT2 score_batch {-sc.mean():.4f} | CT2 generate scores "
          f"{(-np.mean(gen.scores) if gen.scores else float('nan')):.4f} (cumulative? {gen.scores[:3] if gen.scores else None})"
          f" | same ids {gen.sequences_ids[0] == cont}")
