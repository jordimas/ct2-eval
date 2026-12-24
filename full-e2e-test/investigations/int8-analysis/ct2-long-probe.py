import os, sys, time
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0, '/home/jordi/sc/ct2-eval/full-e2e-test')
import ctranslate2
from models import MODELS
from tasks import lm_long_load, _tok

name = sys.argv[1]
cfg = MODELS[name + '_long']
tok = _tok(cfg)
full = lm_long_load(cfg, 1)['ids'][0]
sizes = [128, 512, len(full)]
results = {}
for compute in ('float32', 'int8_float32', 'int8_float16'):
    model = ctranslate2.Generator('run/' + name + '-float32', device='cuda', compute_type=compute)
    print('compute', compute, 'effective', model.compute_type, flush=True)
    results[compute] = []
    for size in sizes:
        ids = full[:1] + full[-(size-1):]
        start = time.monotonic()
        out = model.generate_batch([tok.convert_ids_to_tokens(ids)], max_length=32, sampling_topk=1, include_prompt_in_result=False)
        result = out[0].sequences_ids[0]
        results[compute].append(result)
        print('result', size, compute, 'time', round(time.monotonic()-start, 2), 'ids', result, flush=True)
    del model
for i, size in enumerate(sizes):
    base = results['float32'][i]
    for compute in ('int8_float32','int8_float16'):
        other = results[compute][i]
        first = next((j for j,(a,b) in enumerate(zip(base,other)) if a != b), min(len(base),len(other)))
        print('comparison', size, compute, 'first_differing_token_zero_index', first, 'lengths', len(base),len(other), flush=True)
