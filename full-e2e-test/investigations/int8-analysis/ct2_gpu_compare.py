import os, sys
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0, '/home/jordi/sc/ct2-eval/full-e2e-test')
import ctranslate2
from models import MODELS
from tasks import TASKS, METRICS
name, compute = sys.argv[1:]
cfg = MODELS[name]
task = TASKS[cfg['task']]
data = task['load'](cfg, 30)
for holder, names in ((ctranslate2, ['Translator', 'Generator', 'Encoder']), (ctranslate2.models, ['Whisper', 'Wav2Vec2'])):
    for n in names:
        orig = getattr(holder, n)
        setattr(holder, n, lambda *a, _o=orig, **kw: _o(*a, **{**kw, 'compute_type': compute}))
out = task['ct2']('/home/jordi/sc/ct2-eval/full-e2e-test/run/' + name + '-int8', cfg, data, 'cuda', 2)()
print('RESULT', name, compute, METRICS[cfg['metric']][0](out, data, None), flush=True)
