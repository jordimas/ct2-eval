import json, os, sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import ctranslate2, numpy as np
from transformers import AutoProcessor
from models import MODELS
from tasks import asr_load, _to_np, _norm
root = Path(__file__).resolve().parents[2]; cfg=MODELS['wav2vec2bert']; data=asr_load(cfg,100)
hf=json.loads((root/'run/hfref-wav2vec2bert-cpu-100.json').read_text())['outputs']
proc=AutoProcessor.from_pretrained(cfg['hf']); ids=[2,3,4,15,39,41,44,57,68]
features=[]
for i in ids:
    p=proc(data['audio'][i],sampling_rate=16000,return_tensors='np')
    features.append(np.ascontiguousarray(p.input_features[:,:int(p.attention_mask.sum()),:]))
results={}
for name,saved,compute in [('ref','float32','float32'),('weight','int8','float32'),('int32','int8','int8_float32'),('int16','int8','int8_float16')]:
    model=ctranslate2.models.Wav2Vec2Bert(str(root / ('run/wav2vec2bert-'+saved)),device='cuda',compute_type=compute)
    print('MODE',name,model.compute_type,flush=True)
    zs=[]
    for i,f in zip(ids,features):
        z=_to_np(model.encode(ctranslate2.StorageView.from_array(f)))[0]; zs.append(z)
        txt=_norm(proc.decode(z.argmax(-1)))
        print('ITEM',name,i,'same_hf',txt==hf[i],'text',txt,flush=True)
    results[name]=zs; del model
for name in ['weight','int32','int16']:
    for i,a,b in zip(ids,results['ref'],results[name]):
        changed=a.argmax(-1)!=b.argmax(-1); part=np.partition(a,-2,axis=-1); margins=part[:,-1]-part[:,-2]
        print('STATS',name,i,'changed',int(changed.sum()),'of',len(changed),'margin_median',float(np.median(margins[changed])) if changed.any() else None,'rmse',float(np.sqrt(np.mean((a-b)**2))),flush=True)
