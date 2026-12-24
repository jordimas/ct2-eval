import os,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import ctranslate2,numpy as np
from transformers import AutoProcessor
from models import MODELS
from tasks import asr_load,_to_np,_norm
root=Path(__file__).resolve().parents[2];cfg=MODELS['wav2vec2bert']; data=asr_load(cfg,100);proc=AutoProcessor.from_pretrained(cfg['hf']);ids=[15,41,68]
features=[]
for i in ids:
    p=proc(data['audio'][i],sampling_rate=16000,return_tensors='np');features.append(np.ascontiguousarray(p.input_features[:,:int(p.attention_mask.sum()),:]))
results={}
for name,path in [('runtime',root/'run/wav2vec2bert-float32'),('saved',root/'run/wav2vec2bert-int8'),('hybrid','/tmp/ct2-wav-hybrid')]:
    model=ctranslate2.models.Wav2Vec2Bert(str(path),device='cuda',compute_type='int8_float32');zs=[]
    for i,f in zip(ids,features):
        z=_to_np(model.encode(ctranslate2.StorageView.from_array(f)))[0];zs.append(z)
        print('ITEM',name,i,_norm(proc.decode(z.argmax(-1))),flush=True)
    results[name]=zs;del model
for name in ['saved','hybrid']:
    for i,a,b in zip(ids,results['runtime'],results[name]):
        print('DIFF',name,i,'max',float(np.max(abs(a-b))),'rmse',float(np.sqrt(np.mean((a-b)**2))),'changed',int((a.argmax(-1)!=b.argmax(-1)).sum()),flush=True)
