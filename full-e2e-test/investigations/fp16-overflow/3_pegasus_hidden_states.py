import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
name = "google/pegasus-xsum"
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float32).eval()
art = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test[:1]")[0]["article"]
x = tok(art, return_tensors="pt", truncation=True, max_length=512)
with torch.no_grad():
    enc = m.get_encoder()(**x, output_hidden_states=True)
print("pegasus-xsum encoder hidden-state max|x| per layer (fp32):")
print("  ", [round(float(h.abs().max())) for h in enc.hidden_states])
# FFN intermediate (fc1 output) per encoder layer
vals = []
for i, l in enumerate(m.model.encoder.layers):
    l.fc1.register_forward_hook(lambda mo, inp, out, i=i: vals.append((i, float(out.abs().max()))))
with torch.no_grad():
    m.get_encoder()(**x)
print("  fc1 (FFN pre-activation) max per layer:", [round(v) for _, v in vals])
print("  fp16 max = 65504; layers where hidden state > 65504:", [i for i, h in enumerate(enc.hidden_states) if float(h.abs().max()) > 65504])
