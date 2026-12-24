import os,sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'; os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from models import MODELS
from tasks import lm_load
torch.set_grad_enabled(False)
name=MODELS['llama']['hf']; tok=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32).cuda().eval()
ids=[tok(p,return_tensors='pt').input_ids[:,-1500:].cuda() for p in lm_load(MODELS['llama'],1)['prompt']]
mods={n:v for n,v in m.named_modules() if isinstance(v,torch.nn.Linear)}
def q(x,dim):
 f=x.float(); s=f.abs().amax(dim=dim,keepdim=True).clamp(min=1e-20)/127
 return ((f/s).round().clamp(-127,127)*s)
qw={n:q(v.weight,1) for n,v in mods.items()}
orig={n:v.forward for n,v in mods.items()}
groups={'none':lambda n:False,'all':lambda n:True,'qkv':lambda n:n.endswith(('q_proj','k_proj','v_proj')),'mlp_up':lambda n:n.endswith(('gate_proj','up_proj')),'mlp_down':lambda n:n.endswith('down_proj')}
for dtype in (torch.float32,torch.float16,torch.bfloat16):
 m.to(dtype=dtype)
 for group,select in groups.items():
  for n,mod in mods.items():
   if select(n): mod.forward=lambda x,mod=mod,n=n:torch.nn.functional.linear(q(x,-1).to(dtype),qw[n].to(dtype),mod.bias)
   else: mod.forward=orig[n]
  outs=[m(x).logits[0,-1].float() for x in ids]
  if dtype==torch.float32 and group=='none': ref=outs
  for i,(a,b) in enumerate(zip(outs,ref)):
   print('RESULT',dtype,group,i,'top',a.argmax().item(),'ref_top',b.argmax().item(),'rmse',(a-b).square().mean().sqrt().item(),'maxdiff',(a-b).abs().max().item(),'bad',(~a.isfinite()).sum().item(),flush=True)
