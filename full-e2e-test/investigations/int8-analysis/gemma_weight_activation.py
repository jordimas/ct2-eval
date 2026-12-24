"""Ablate INT8 weights and activations on identical ROCm Gemma prompts.

Run from full-e2e-test; requires matching float32 and int8 converted models.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctranslate2
import numpy as np
from models import MODELS
from tasks import _tok, lm_long_load

cfg = MODELS['gemma3_long']
tok = _tok(cfg)
full = lm_long_load(cfg, 3)['ids']
prompts = [(i, n, ids[:1] + ids[-(n-1):]) for i, ids in enumerate(full) for n in (256, len(ids))]
outputs = {}
quantized_model = os.environ.get('GEMMA_INT8_MODEL', 'run/gemma3-int8')
cases = [('float32', 'run/gemma3-float32', 'float32'),
         ('weights_only', quantized_model, 'float32'),
         ('weights_activations', quantized_model, 'int8_float32')]
for name, path, compute in cases:
    model = ctranslate2.Generator(path, device='cuda', compute_type=compute)
    print(json.dumps({'case': name, 'effective': model.compute_type}), flush=True)
    for doc, n, ids in prompts:
        result = model.generate_batch([tok.convert_ids_to_tokens(ids)], max_length=32,
                                      sampling_topk=1, include_prompt_in_result=False,
                                      return_logits_vocab=True)[0]
        outputs[(name, doc, n)] = (result.sequences_ids[0], result.logits[0])
    del model

def cpu(value):
    if value.device != 'cpu':
        value = value.to_device(ctranslate2.Device.cpu)
    return np.asarray(value.to(ctranslate2.DataType.float32)).reshape(-1)

for doc, n, _ in prompts:
    ref, ref_logits = outputs[('float32', doc, n)]
    row = {'doc': doc, 'prompt_tokens': n}
    for name in ('weights_only', 'weights_activations'):
        ids, logits = outputs[(name, doc, n)]
        first = next((i for i, (a, b) in enumerate(zip(ref, ids)) if a != b), min(len(ref), len(ids)))
        a = cpu(ref_logits[0])
        b = cpu(logits[0])
        detail = {'first_difference': first, 'first_logit_rmse': float(np.sqrt(np.mean((a-b)**2)))}
        if first < len(ref) and first < len(ids):
            a = cpu(ref_logits[first])
            b = cpu(logits[first])
            detail['float_margin_over_other_choice'] = float(a[ref[first]] - a[ids[first]])
            detail['same_prefix_logit_rmse'] = float(np.sqrt(np.mean((a-b)**2)))
        row[name] = detail
    print(json.dumps(row), flush=True)
