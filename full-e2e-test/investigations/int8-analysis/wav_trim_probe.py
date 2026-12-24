import json, os, sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import ctranslate2, numpy as np
from transformers import AutoProcessor
from models import MODELS
from tasks import asr_load, _to_np, _norm, score_wer
root = Path(__file__).resolve().parents[2]
cfg = MODELS['wav2vec2bert']; data = asr_load(cfg,100)
hf = json.loads((root / 'run/hfref-wav2vec2bert-cpu-100.json').read_text())['outputs']
proc = AutoProcessor.from_pretrained(cfg['hf'])
features = []
for a in data['audio']:
    p = proc(a,sampling_rate=16000,return_tensors='np')
    features.append(np.ascontiguousarray(p.input_features[:,:int(p.attention_mask.sum()),:]))
for compute in ('float32','int8_float32'):
    model = ctranslate2.models.Wav2Vec2Bert(str(root / 'run/wav2vec2bert-float32'),device='cuda',compute_type=compute)
    out = []
    for i,f in enumerate(features):
        z = _to_np(model.encode(ctranslate2.StorageView.from_array(f)))[0]
        out.append(_norm(proc.decode(z.argmax(-1))))
        if i % 20 == 0: print('PROGRESS',compute,i,flush=True)
    print('RESULT',compute,'mismatches',[i for i,(a,b) in enumerate(zip(out,hf)) if a!=b], 'wer',score_wer(out,data,hf),flush=True)
    del model
