"""HF fake-quantization family ablations on one Gemma3 long prompt, ROCm."""
import json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from models import MODELS
from tasks import lm_long_load

cfg = MODELS['gemma3_long']
doc = int(sys.argv[1]) if len(sys.argv) > 1 else 0
prefix_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ids = lm_long_load(cfg, doc + 1)['ids'][doc]
model = AutoModelForCausalLM.from_pretrained(cfg['hf'], dtype=torch.float32).to('cuda').eval()
modules = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
groups = {'qkv': lambda n: n.endswith(('q_proj', 'k_proj', 'v_proj')),
          'attention_out': lambda n: n.endswith('o_proj'),
          'mlp_gate_up': lambda n: n.endswith(('gate_proj', 'up_proj')),
          'mlp_down': lambda n: n.endswith('down_proj'),
          'head': lambda n: n == 'lm_head'}
x = torch.tensor([ids], device='cuda')
def q8(v, dim):
    scale = v.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / 127
    return (v / scale).round().clamp(-127, 127) * scale
def forward():
    with torch.inference_mode():
        return model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
for _ in range(prefix_tokens):
    token = forward().argmax().view(1, 1)
    x = torch.cat((x, token), dim=1)
baseline = forward()
print(json.dumps({'doc': doc, 'prefix_tokens': prefix_tokens, 'baseline_top': int(baseline.argmax()), 'top2_margin': float(torch.topk(baseline,2).values.diff().abs().item())}), flush=True)
for group, selector in groups.items():
    selected = [(n,m) for n,m in modules.items() if selector(n)]
    originals = [(m,m.forward) for _,m in selected]
    with torch.no_grad():
        quant = {m: q8(m.weight.detach(), 1) for _,m in selected}
    for mode in ('weight_only', 'weight_activation'):
        for _, m in selected:
            m.forward = lambda t, m=m: F.linear(q8(t, -1) if mode == 'weight_activation' else t, quant[m], m.bias)
        y = forward()
        print(json.dumps({'group':group, 'mode':mode, 'modules':len(selected), 'top':int(y.argmax()),
                          'rmse':float(((y-baseline)**2).mean().sqrt()),
                          'baseline_top_logit_delta':float(y[baseline.argmax()]-baseline[baseline.argmax()])}), flush=True)
    for m, original in originals: m.forward = original
    del quant
