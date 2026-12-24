import json, os, sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctranslate2, numpy as np, torch
from transformers import AutoProcessor, AutoModelForCTC
from models import MODELS
from tasks import asr_load, _to_np, _norm

root = Path(__file__).resolve().parents[2]
cfg = MODELS['wav2vec2bert']
data = asr_load(cfg, 100)
hf_ref = json.loads((root / 'run/hfref-wav2vec2bert-cpu-100.json').read_text())['outputs']
proc = AutoProcessor.from_pretrained(cfg['hf'])
mode = sys.argv[1]
if mode == 'hf':
    hf = AutoModelForCTC.from_pretrained(cfg['hf'], dtype=torch.float32).cuda().eval()
else:
    ct = ctranslate2.models.Wav2Vec2Bert(str(root / 'run/wav2vec2bert-float32'), device='cuda', compute_type='float32')
    print('CT2 compute',ct.compute_type,'torch',torch.__version__,flush=True)
for i in [20,23,35]:
    inputs = proc(data['audio'][i], sampling_rate=16000, return_tensors='pt')
    a = inputs['input_features'].numpy()
    if mode == 'hf':
        with torch.inference_mode():
            z = hf(**{k:v.cuda() for k,v in inputs.items()}).logits.cpu().numpy()[0]
            plain = hf(input_features=inputs['input_features'].cuda()).logits.cpu().numpy()[0]
        np.savez('/tmp/ct2-wav-hf-'+str(i)+'.npz', z=z, plain=plain, features=a)
        continue
    stored = np.load('/tmp/ct2-wav-hf-'+str(i)+'.npz')
    z, plain = stored['z'], stored['plain']
    assert np.array_equal(a,stored['features'])
    c = _to_np(ct.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(a))))[0]
    print('ITEM',i,'keys',list(inputs),'shapes',z.shape,c.shape,flush=True)
    print('HF_CACHE',hf_ref[i],flush=True)
    print('HF_SAME',_norm(proc.decode(z.argmax(-1))),'HF_NO_MASK',_norm(proc.decode(plain.argmax(-1))),flush=True)
    print('CT2_SAME',_norm(proc.decode(c.argmax(-1))),flush=True)
    diff=z-c; ia=z.argmax(-1); ib=c.argmax(-1); top=np.partition(z,-2,axis=-1)
    print('STATS rmse',float(np.sqrt(np.mean(diff**2))),'max',float(abs(diff).max()),'changed frames',int((ia!=ib).sum()),'margins',(top[:,-1]-top[:,-2])[ia!=ib].tolist(),flush=True)
    print('NO_MASK_STATS rmse',float(np.sqrt(np.mean((plain-c)**2))),'max',float(np.max(np.abs(plain-c))),'changed frames',int((plain.argmax(-1)!=ib).sum()),'mask values',np.unique(inputs['attention_mask'].numpy(),return_counts=True),flush=True)
    n = int(inputs['attention_mask'].sum())
    trimmed = _to_np(ct.encode(ctranslate2.StorageView.from_array(np.ascontiguousarray(a[:,:n,:]))))[0]
    print('TRIM',a.shape,'to',n,'output',trimmed.shape,'text',_norm(proc.decode(trimmed.argmax(-1))),flush=True)
