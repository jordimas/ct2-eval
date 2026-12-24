import json, os, sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctranslate2, numpy as np
from transformers import AutoProcessor
from models import MODELS
from tasks import asr_load, _to_np, _norm, score_wer

root = Path(__file__).resolve().parents[2]
cfg = MODELS['wav2vec2bert']
data = asr_load(cfg, 100)
proc = AutoProcessor.from_pretrained(cfg['hf'])
hf = json.loads((root / 'run/hfref-wav2vec2bert-cpu-100.json').read_text())['outputs']
features = [np.ascontiguousarray(proc(a, sampling_rate=16000, return_tensors='np').input_features) for a in data['audio']]
all_logits, all_text = {}, {}
for compute in ('float32', 'int8_float32', 'int8_float16'):
    model = ctranslate2.models.Wav2Vec2Bert(str(root / 'run/wav2vec2bert-float32'), device='cuda', compute_type=compute, intra_threads=2)
    print('MODE', compute, 'effective', model.compute_type, flush=True)
    logits, texts = [], []
    for i, f in enumerate(features):
        z = _to_np(model.encode(ctranslate2.StorageView.from_array(f)))[0]
        logits.append(z)
        texts.append(_norm(proc.decode(z.argmax(-1))))
        if i % 20 == 0: print('PROGRESS', compute, i, flush=True)
    all_logits[compute], all_text[compute] = logits, texts
    print('SUMMARY', compute, 'count', len(texts), 'mismatch_hf', sum(a != b for a,b in zip(texts,hf)), 'wer', score_wer(texts,data,hf), flush=True)
    print('MISMATCH_HF_INDICES', compute, [i for i,(a,b) in enumerate(zip(texts,hf)) if a != b], flush=True)
    del model
for compute in ('int8_float32','int8_float16'):
    for i,(a,b) in enumerate(zip(all_logits['float32'],all_logits[compute])):
        top = a.argmax(-1); top2 = np.partition(a, -2, axis=-1)[:,-2]
        changed = top != b.argmax(-1)
        if all_text['float32'][i] != all_text[compute][i]:
            print('DIFF', compute, i, 'frame_changes', int(changed.sum()), '/',len(changed), 'margin_changed', float(np.median((a.max(-1)-top2)[changed])) if changed.any() else None, 'rmse',float(np.sqrt(np.mean((a-b)**2))), 'ref',data['ref'][i], 'hf',hf[i], 'float',all_text['float32'][i], 'int8',all_text[compute][i], flush=True)
