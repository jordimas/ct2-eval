import sys,numpy as np,ctranslate2
sys.path.insert(0,'/home/jordi/sc/ct2-eval/full-e2e-test')
from models import MODELS
from tasks import enc_load,enc_run_ct2,score_spearman
cfg=MODELS['distilbert']; data=enc_load(cfg,100); orig=ctranslate2.Encoder
base='/home/jordi/sc/ct2-eval/full-e2e-test/run/distilbert-'
outs={}
for saved,compute in [('float32','float32'),('int8','float32'),('int8','int8_float32')]:
 ctranslate2.Encoder=lambda *a,**kw:orig(*a,**kw,compute_type=compute)
 out=enc_run_ct2(base+saved,cfg,data,'cpu',4)(); outs[compute+saved]=out
 print(saved,compute,'spearman',score_spearman(out,data,None),'rmse',np.sqrt(np.mean((out-outs['float32float32'])**2)),flush=True)
