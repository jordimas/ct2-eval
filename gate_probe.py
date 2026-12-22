import io, json, os, sys, random, time, re
from pathlib import Path
import numpy as np
random.seed(0)
np.random.seed(0)
if sys.argv[1]=='prepare':
    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    import soundfile
    snapshot_download('Systran/faster-whisper-tiny', revision='d90ca5fe260221311c53c58e660288d3deb8d356',local_dir='model',allow_patterns=['*.json','model.bin','vocabulary.*'])
    ds=load_dataset('hf-internal-testing/librispeech_asr_dummy','clean',revision='5be91486e11a2d616f4ec5db8d3fd248585ac07a',split='validation',streaming=True).cast_column('audio',Audio(decode=False))
    rows=[]
    for i,x in enumerate(ds):
        audio,sr=soundfile.read(io.BytesIO(x['audio']['bytes']))
        assert sr==16000
        np.save(f'{i}.npy',audio)
        rows.append((x['id'],x['text'].lower()))
    Path('samples.json').write_text(json.dumps(rows))
    print(len(rows));sys.exit()
import ctranslate2, jiwer
from faster_whisper import WhisperModel
print(ctranslate2.__file__)
label=sys.argv[1].rsplit('-',1)[0]
if label!='pypi':
    assert Path(ctranslate2.__file__).resolve().is_relative_to(Path(label,'site').resolve())
rows=json.loads(Path('samples.json').read_text())[:int(sys.argv[2])]
model=WhisperModel('model',device='cpu',compute_type='auto',cpu_threads=2,num_workers=1)
assert model.model.compute_type=='int8_float32'
def transcribe(i):
    segments,_=model.transcribe(np.load(f'{i}.npy'),language='en',temperature=0.0,vad_filter=False)
    return ' '.join(s.text for s in segments).strip().lower()
import hashlib
with open('results/'+sys.argv[1]+'.hash','w') as f:
    for i in range(len(rows)):
        features=model.feature_extractor(np.load(f'{i}.npy'))
        print(hashlib.sha256(features.tobytes()).hexdigest(),file=f)
transcribe(0)
start=time.monotonic()
out=[]
for i,(id,ref) in enumerate(rows):
    hyp=transcribe(i)
    out.append([id,ref,hyp])
    if i+1 in (20,len(rows)):
        for norm in (False,True):
            def clean(t):return re.sub('[.,?!:;]','',t) if norm else t
            z=jiwer.process_words([clean(r) for _,r,h in out],[clean(h) for _,r,h in out])
            print(sys.argv[1],len(out),norm,z.wer,z.substitutions,z.deletions,z.insertions,round(time.monotonic()-start,2),flush=True)
        Path('results/'+sys.argv[1]+'.json').write_text(json.dumps(out,indent=2))
