import hashlib, struct, sys
def parse(path):
    with open(path,'rb') as f:
        def u(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize(fmt)))[0]
        def s(): return f.read(u('H'))[:-1].decode()
        version=u('I'); spec=s(); revision=u('I'); count=u('I'); variables={}
        for _ in range(count):
            name=s(); shape=tuple(u('I') for _ in range(u('B'))); dtype=u('B'); n=u('I'); offset=f.tell()
            variables[name]=(shape,dtype,n,offset)
            f.seek(n,1)
        aliases={s():s() for _ in range(u('I'))}
        return (version,spec,revision),variables,aliases
pa,pb=sys.argv[1:]; ha,a,aa=parse(pa); hb,b,bb=parse(pb)
print('headers',ha,hb,'variables',len(a),len(b),'aliases',len(aa),len(bb))
print('unique names',sorted(set(a)-set(b)),sorted(set(b)-set(a))[:20])
print('aliases differ',[(k,aa.get(k),bb.get(k)) for k in sorted(set(aa)|set(bb)) if aa.get(k)!=bb.get(k)][:40])
with open(pa,'rb') as fa,open(pb,'rb') as fb:
    for k in sorted(set(a)&set(b)):
        sa,da,na,oa=a[k]; sb,db,nb,ob=b[k]
        if sa!=sb: print('shape mismatch',k,sa,sb)
        if da==db and na==nb:
            fa.seek(oa);fb.seek(ob)
            xa=fa.read(na);xb=fb.read(nb)
            if xa!=xb: print('same-type data differs',k,sa,da,na)
