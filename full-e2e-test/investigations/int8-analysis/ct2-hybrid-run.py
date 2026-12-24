import os,sys,time,json,resource
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
sys.path.insert(0,'/home/jordi/sc/ct2-eval/full-e2e-test')
import ctranslate2
from models import MODELS
from tasks import lm_load,_tok,_first_line,_f1
name=sys.argv[1]; device=sys.argv[2]; n=int(sys.argv[3]); mode=os.getenv('CT2_PROBE_GROUP','none')
cfg=MODELS[name]; data=lm_load(cfg,n);tok=_tok(cfg)
prompts=[tok.convert_ids_to_tokens(tok.encode(p)[-1500:]) for p in data['prompt']]
start=time.monotonic();m=ctranslate2.Generator('run/'+name+'-float32',device=device,compute_type='int8_float32',intra_threads=2); print('MODEL',m.compute_type,'load_s',time.monotonic()-start,flush=True)
start=time.monotonic();r=m.generate_batch(prompts,max_length=16,sampling_topk=1,include_prompt_in_result=False,max_batch_size=4);elapsed=time.monotonic()-start
outs=[_first_line(tok.decode(x.sequences_ids[0],skip_special_tokens=True)) for x in r]
scores=[max(_f1(out,g) for g in gold) for out,gold in zip(outs,data['answers'])]
print('RESULT',json.dumps({'model':name,'mode':mode,'device':device,'n':n,'F1':sum(scores)*100/len(scores),'seconds':elapsed,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'outputs':outs,'scores':scores}),flush=True)
