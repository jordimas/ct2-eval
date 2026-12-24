import os,sys,json
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'; os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import ctranslate2,numpy as np
from models import MODELS
from tasks import lm_load,_tok
name=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 10
cfg=MODELS[name]; tok=_tok(cfg); data=lm_load(cfg,n)
prompts=[tok.convert_ids_to_tokens(tok.encode(p)[-1500:]) for p in data['prompt']]
scores={}
for dtype in ('int8_float32','int8_float16','int8_bfloat16','float16'):
 model=ctranslate2.Generator('run/'+name+'-int8',device='cuda',compute_type=dtype)
 scores[dtype]=[]
 for p in prompts:
  r=model.generate_batch([p],max_length=1,sampling_topk=1,return_logits_vocab=True,include_prompt_in_result=False)[0]
  v=r.logits[0][0]
  if v.device!='cpu': v=v.to_device(ctranslate2.Device.cpu)
  v=v.to(ctranslate2.DataType.float32)
  scores[dtype].append(np.asarray(v,dtype=np.float32))
 print('computed',dtype,'effective',model.compute_type,flush=True)
 del model
for i in range(len(prompts)):
 base=scores['int8_float32'][i]; top=np.argsort(base)[-2:]; line={'sample':i,'base_top':int(top[-1]),'margin':float(base[top[-1]]-base[top[-2]])}
 for dt in ('int8_float16','int8_bfloat16','float16'):
  a=scores[dt][i]; diff=a-base; line[dt]={'argmax':int(a.argmax()),'rmse':float(np.sqrt(np.mean(diff**2))),'max_abs':float(np.max(np.abs(diff))),'nonfinite':int((~np.isfinite(a)).sum())}
 print(json.dumps(line),flush=True)
