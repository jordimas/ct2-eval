import subprocess, sys, pathlib, numpy as np, torch, ctranslate2
from transformers import AutoTokenizer, AutoModelForCausalLM
name = "EleutherAI/pythia-160m"
tok = AutoTokenizer.from_pretrained(name)
ids = tok("The quick brown fox jumps over the lazy dog.", add_special_tokens=False)["input_ids"]
toks = [tok.convert_ids_to_tokens(ids)]

# float32 activation ranges per layer (HF, CPU)
m = AutoModelForCausalLM.from_pretrained(name).eval()
with torch.no_grad():
    hs = m(torch.tensor([ids]), output_hidden_states=True).hidden_states
print("HF fp32 hidden-state absmax per layer:", [round(float(h.abs().max()), 1) for h in hs], flush=True)
print("   per-token absmax at last layer input:", [round(float(x), 1) for x in hs[-2][0].abs().amax(-1)], flush=True)

for k in (5, 6, 8, 10, 11):
    d = f"/tmp/fp16-overflow-neox-{k}"
    mk = AutoModelForCausalLM.from_pretrained(name, num_hidden_layers=k)
    mk.save_pretrained(d); tok.save_pretrained(d)
    subprocess.run([str(pathlib.Path(sys.executable).parent / "ct2-transformers-converter"),
                    "--model", d, "--output_dir", d + "-ct2", "--quantization", "float32", "--force"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    g = ctranslate2.Generator(d + "-ct2", device="cuda", compute_type="float16")
    r = g.forward_batch(toks); r = r.to_device(ctranslate2.Device.cpu) if r.device != "cpu" else r
    print(f"layers={k:2} cuda float16 nan={int(np.isnan(np.array(r).astype(np.float32)).sum())}", flush=True)
