"""Paired Qwen3 SQuAD comparison using matched inputs and explicit compute types."""
import json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_DATASETS_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctranslate2
import numpy as np
from models import MODELS
from tasks import lm_load, _tok, _first_line, _f1

cfg = MODELS['qwen3']
n = int(sys.argv[1]) if len(sys.argv)>1 else 100
device = sys.argv[2] if len(sys.argv)>2 else 'cuda'
data = lm_load(cfg,n)
tok = _tok(cfg)
prompts = [tok.convert_ids_to_tokens(tok.encode(p)[-1500:]) for p in data['prompt']]
cases = [('float32', 'float32', 'float32'), ('weights_only', 'int8', 'float32'),
         ('int8', 'int8', 'int8_float32')]
if len(sys.argv)>3 and sys.argv[3] == 'int8-only':
    cases = [cases[-1]]
results = {}
for name, saved, compute in cases:
    model = ctranslate2.Generator('run/qwen3-'+saved, device=device,
                                  compute_type=compute, intra_threads=2)
    print('started', name, 'effective', model.compute_type, flush=True)
    res = model.generate_batch(prompts, max_length=16, sampling_topk=1,
                               include_prompt_in_result=False, max_batch_size=4)
    outs = [_first_line(tok.decode(r.sequences_ids[0], skip_special_tokens=True)) for r in res]
    scores = [max(_f1(out,g) for g in gold) for out,gold in zip(outs,data['answers'])]
    results[name] = {'outputs':outs,'scores':scores}
    print('done', name, 'F1', round(100*np.mean(scores),4), flush=True)
    del model
results['answers'] = data['answers']
outfile = Path('investigations/int8-analysis/qwen3_paired_'+device+'.json')
outfile.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
if 'float32' not in results:
    sys.exit(0)
baseline = np.asarray(results['float32']['scores'])
for name in ('weights_only','int8'):
    vals=np.asarray(results[name]['scores']); delta=vals-baseline
    rng=np.random.default_rng(42)
    boot=np.mean(rng.choice(delta, size=(10000,len(delta)),replace=True),axis=1)*100
    print(name,'changed_outputs',sum(a!=b for a,b in zip(results['float32']['outputs'],results[name]['outputs'])),
          'improved',int((delta>0).sum()),'worsened',int((delta<0).sum()),
          'delta',float(delta.mean()*100),'bootstrap95',np.percentile(boot,[2.5,97.5]).tolist(), flush=True)
