import os,sys,torch
os.environ['HF_HUB_OFFLINE']='1'; os.environ['HF_DATASETS_OFFLINE']='1'
from transformers import AutoModelForCausalLM,AutoTokenizer
from datasets import load_dataset
dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[sys.argv[1]]
name='TinyLlama/TinyLlama-1.1B-Chat-v1.0'
tok=AutoTokenizer.from_pretrained(name)
m=AutoModelForCausalLM.from_pretrained(name,dtype=dtype).cuda().eval()
ds=load_dataset('rajpurkar/squad',split='validation[:3]')
stats={}
def q(x,dim):
    f=x.float(); s=f.abs().amax(dim=dim,keepdim=True).clamp(min=1e-20)/127
    return ((f/s).round().clamp(-127,127)*s).to(dtype)
for n,mod in m.named_modules():
    if isinstance(mod,torch.nn.Linear):
        def forward(x, mod=mod,n=n):
            v=x.float(); bad=(~v.isfinite()).sum().item(); a=v.abs()
            if bad or a.max().item()>60000: print('RANGE',n,'bad',bad,'max',a.max().item(),flush=True)
            return torch.nn.functional.linear(q(x,-1),q(mod.weight,1),mod.bias)
        mod.forward=forward
with torch.no_grad():
 for row in ds:
    ids=tok(f"Context: {row['context']}\nQuestion: {row['question']}\nAnswer: {row['answers']['text'][0]}",return_tensors='pt',truncation=True,max_length=400).input_ids.cuda()
    out=m(ids).logits.float()
    print('LOGITS',sys.argv[1],out.abs().max().item(),'bad',(~out.isfinite()).sum().item(),flush=True)
