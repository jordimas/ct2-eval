"""Teacher-forced simulated Qwen3 INT8, separating weights and activations."""
import os,sys
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
torch.set_grad_enabled(False)
name='Qwen/Qwen3-0.6B-Base'; tok=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32).cuda().eval()
rows=load_dataset('rajpurkar/squad',split=f'validation[:{int(sys.argv[1]) if len(sys.argv)>1 else 3}]')
ids=[tok(f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {r['answers']['text'][0]}",return_tensors='pt',truncation=True,max_length=400).input_ids.cuda() for r in rows]
mods={n:v for n,v in m.named_modules() if isinstance(v,torch.nn.Linear)}
orig={n:v.forward for n,v in mods.items()}
def q(x,dim):
 s=x.abs().amax(dim=dim,keepdim=True).clamp(min=1e-8)/127
 return (x/s).round().clamp(-127,127)*s
qw={n:q(v.weight,1) for n,v in mods.items()}
for group in ('gate_up','all'):
 for mode in ('none','weights','activations','both'):
  for n,mod in mods.items():
   selected=group=='all' or n.endswith(('gate_proj','up_proj'))
   if not selected or mode=='none': mod.forward=orig[n];continue
   mod.forward=lambda x,mod=mod,n=n:torch.nn.functional.linear(q(x,-1) if mode in ('activations','both') else x,qw[n] if mode in ('weights','both') else mod.weight,mod.bias)
  loss=0;count=0
  for x in ids:
   logits=m(x).logits[:,:-1].float()
   loss+=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),x[:,1:].reshape(-1),reduction='sum').item();count+=x.shape[1]-1
  print('RESULT',group,mode,'nll',loss/count,'tokens',count,flush=True)
