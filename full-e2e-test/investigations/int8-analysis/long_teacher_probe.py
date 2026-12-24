"""Compare common-prefix scores and greedy continuations across ROCm compute types.

Run from full-e2e-test with a cached SQuAD dataset and converted float32 model.
Short prompts retain the first token and the end of each original long prompt.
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
from tasks import lm_long_load, _tok

name = sys.argv[1]
num_docs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
skip_scores = '--no-score' in sys.argv
cfg = MODELS[name + '_long']
tok = _tok(cfg)
full_prompts = lm_long_load(cfg, num_docs)['ids']
inputs = [(doc, length, ids[:1] + ids[-(length - 1):])
          for doc, ids in enumerate(full_prompts)
          for length in (256, len(ids))]
data = {}
for compute in ('float32', 'int8_float32'):
    model = ctranslate2.Generator('run/' + name + '-float32', device='cuda', compute_type=compute)
    print(json.dumps({'model': name, 'compute': compute, 'effective': model.compute_type}), flush=True)
    for doc, length, ids in inputs:
        prompt = tok.convert_ids_to_tokens(ids)
        result = model.generate_batch([prompt], max_length=32, sampling_topk=1,
                                      include_prompt_in_result=False,
                                      return_logits_vocab=(compute == 'float32'))[0]
        generated = list(result.sequences_ids[0])
        item = {'ids': generated}
        if compute == 'float32':
            item['logits'] = result.logits[0]
        data[(compute, doc, length)] = item
        if compute != 'float32':
            base = data[('float32', doc, length)]
            ref = base['ids']
            ix = next((i for i, (a, b) in enumerate(zip(ref, generated)) if a != b), min(len(ref), len(generated)))
            margin = None
            if ix < len(ref) and ix < len(generated):
                row = base['logits'][ix]
                if row.device != 'cpu':
                    row = row.to_device(ctranslate2.Device.cpu)
                row = np.asarray(row.to(ctranslate2.DataType.float32)).reshape(-1)
                margin = float(row[ref[ix]] - row[generated[ix]])
            if not skip_scores:
                score = model.score_batch([prompt + tok.convert_ids_to_tokens(ref)], max_input_length=0)[0]
                logp = np.asarray(score.log_probs, dtype=np.float64)
                item['ref_logprobs'] = logp[-len(ref):]
            print(json.dumps({'doc': doc, 'prompt_tokens': length, 'first_difference': ix,
                              'lengths': [len(ref), len(generated)],
                              'float_logit_margin_over_int8_choice': margin}), flush=True)
    if compute == 'float32' and not skip_scores:
        for doc, length, ids in inputs:
            item = data[(compute, doc, length)]
            prompt = tok.convert_ids_to_tokens(ids)
            ref = item['ids']
            score = model.score_batch([prompt + tok.convert_ids_to_tokens(ref)], max_input_length=0)[0]
            item['ref_logprobs'] = np.asarray(score.log_probs, dtype=np.float64)[-len(ref):]
    del model
for doc, length, ids in ([] if skip_scores else inputs):
    a = data[('float32', doc, length)]['ref_logprobs']
    b = data[('int8_float32', doc, length)]['ref_logprobs']
    print(json.dumps({'doc': doc, 'prompt_tokens': length, 'float_reference_mean_nll': float(-a.mean()),
                      'int8_reference_mean_nll': float(-b.mean()),
                      'mean_abs_logprob_difference': float(np.abs(a-b).mean()),
                      'max_abs_logprob_difference': float(np.abs(a-b).max())}), flush=True)
