import os,sys
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,'/home/jordi/sc/ct2-eval/full-e2e-test')
import ctranslate2
from models import MODELS
from tasks import lm_load,_tok
cfg=MODELS['llama'];t=_tok(cfg);i=int(sys.argv[2]) if len(sys.argv)>2 else 0
p=lm_load(cfg,i+1)['prompt'][i]
m=ctranslate2.Generator('run/llama-int8',device='cuda',compute_type=sys.argv[1])
r=m.generate_batch([t.convert_ids_to_tokens(t.encode(p)[-1500:])],max_length=1,return_logits_vocab=True,include_prompt_in_result=False)
print('TOKEN',r[0].sequences_ids,flush=True)
