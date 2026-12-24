import os, shutil, struct
from pathlib import Path
root = Path(__file__).resolve().parents[2] / 'run'
out=Path('/tmp/ct2-wav-hybrid'); out.mkdir(exist_ok=True)
def read(f):
    def u(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
    def s(): return f.read(u('H'))[:-1].decode()
    version=u('I'); spec=s(); revision=u('I'); count=u('I'); vars={}
    for _ in range(count):
        name=s(); shape=tuple(u('I') for _ in range(u('B'))); dtype=u('B'); n=u('I'); offset=f.tell()
        vars[name]=(shape,dtype,n,offset); f.seek(n,1)
    assert u('I')==0
    return version,spec,revision,vars
with open(root/'wav2vec2bert-float32/model.bin','rb') as f,open(root/'wav2vec2bert-int8/model.bin','rb') as q,open(out/'model.bin','wb') as o:
    version,spec,revision,a=read(f); v2,s2,r2,b=read(q)
    assert (version,spec,revision)==(v2,s2,r2)
    names=[k for k in b if not ('conv' in k and k.endswith('/weight_scale'))]
    def u(fmt,x): o.write(struct.pack('<'+fmt,x))
    def s(x): x=x.encode();u('H',len(x)+1);o.write(x+b'\0')
    u('I',version);s(spec);u('I',revision);u('I',len(names))
    for name in names:
        use_float = 'conv' in name and name.endswith('/weight')
        src, meta=(f,a[name]) if use_float else (q,b[name]); shape,dtype,n,offset=meta
        s(name);u('B',len(shape))
        for dim in shape:u('I',dim)
        u('B',dtype);u('I',n);src.seek(offset);o.write(src.read(n))
    u('I',0)
for name in ['config.json','vocabulary.json']:shutil.copyfile(root/'wav2vec2bert-int8'/name,out/name)
print('hybrid artifact:',out,flush=True)
