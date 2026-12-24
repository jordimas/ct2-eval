import os,sys,json,time
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'; os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from models import MODELS
from tasks import lm_load,score_squad_f1,_first_line
torch.set_grad_enabled(False)
n=int(sys.argv[1]) if len(sys.argv)>1 else 10
cfg=MODELS['qwen3']; tok=AutoTokenizer.from_pretrained(cfg['hf']); data=lm_load(cfg,n)
m=AutoModelForCausalLM.from_pretrained(cfg['hf'],dtype=torch.float32).cuda().eval()
mods={n:v for n,v in m.named_modules() if isinstance(v,torch.nn.Linear)}
def q(x,dim):
 s=x.abs().amax(dim=dim,keepdim=True).clamp(min=1e-20)/127
 return (x/s).round().clamp(-127,127)*s
qw={n:q(v.weight,1) for n,v in mods.items()}; orig={n:v.forward for n,v in mods.items()}
groups={'none':lambda n:False,'all':lambda n:True,'head':lambda n:n=='lm_head','qkv':lambda n:n.endswith(('q_proj','k_proj','v_proj')),'attn_out':lambda n:n.endswith('o_proj'),'mlp_up_gate':lambda n:n.endswith(('gate_proj','up_proj')),'mlp_down':lambda n:n.endswith('down_proj'),'all_except_head':lambda n:n!='lm_head','all_except_up_gate':lambda n:not n.endswith(('gate_proj','up_proj'))}
groups['all_except_down']=lambda n:not n.endswith('down_proj')
groups['all_except_mlp']=lambda n:not n.endswith(('gate_proj','up_proj','down_proj'))
if len(sys.argv)>2:
 groups={name:groups[name] for name in sys.argv[2].split(',')}
tok.padding_side='left'
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
sequences=[tok.encode(p)[-1500:] for p in data['prompt']]
for group,select in groups.items():
 for name,mod in mods.items():
  mod.forward=(lambda x,mod=mod,name=name:torch.nn.functional.linear(q(x,-1),qw[name],mod.bias)) if select(name) else orig[name]
 outs=[]; start=time.perf_counter()
 for i in range(0,n,4):
  batch=tok.pad({'input_ids':sequences[i:i+4]},padding=True,return_tensors='pt').to('cuda')
  y=m.generate(**batch,do_sample=False,max_new_tokens=16,pad_token_id=tok.eos_token_id)
  outs.extend(_first_line(tok.decode(t,skip_special_tokens=True)) for t in y[:,batch['input_ids'].shape[1]:])
 torch.cuda.synchronize(); elapsed=time.perf_counter()-start
 if group=='none': ref=outs
 line=json.dumps({'group':group,'n':n,'elapsed_s':elapsed,'f1':score_squad_f1(outs,data,None),'changed':sum(a!=b for a,b in zip(outs,ref)),'outs':outs, 'answers':data['answers'], 'questions':[p.rsplit('Question:',1)[-1].split('Answer:')[0].strip() for p in data['prompt']]})
 print(line,flush=True)
 with open('investigations/int8-analysis/qwen3_mixed_rocm_100.jsonl','a') as f: f.write(line+'\n')
