"""Pair P rank0/rank1 steps by order (DP lockstep) in the scored window; when one rank is full (>=32768) and the
other not, show the non-full rank's reqs / n_new / toks distribution, and the time share."""
import sys, statistics as st, collections
def load(f, t0, t1):
    out=[]
    for line in open(f):
        if not line.startswith('S,'): continue
        p=line.split(',')
        w=float(p[1])
        if w<t0 or w>t1: continue
        out.append((w,float(p[2]),int(p[5]),int(p[6]),int(p[7]),int(p[13]),int(p[16])))
    return out
t0=float(sys.argv[3]); t1=t0+3600
a=load(sys.argv[1],t0,t1); b=load(sys.argv[2],t0,t1)
# align by nearest wall time
import bisect
bw=[x[0] for x in b]
T=collections.Counter(); nf=[]
for x in a:
    i=bisect.bisect_left(bw,x[0]); cands=[j for j in (i-1,i) if 0<=j<len(b)]
    if not cands: continue
    j=min(cands,key=lambda j:abs(bw[j]-x[0]))
    if abs(bw[j]-x[0])>0.2: continue
    y=b[j]; dt=max(x[1],y[1])
    fa=x[4]>=32768; fb=y[4]>=32768
    k='both' if fa and fb else 'one' if fa!=fb else 'none'
    T[k]+=dt
    lost = dt*(2 - min(x[4],32768)/32768 - min(y[4],32768)/32768)/2
    T['lost_'+k]+=lost
    if k=='one':
        z = y if fa else x
        nf.append(z)
tot=sum(v for k,v in T.items() if not k.startswith('lost'))
print({k:f"{v/tot:.1%}" for k,v in T.items()})
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))]
for name,idx in (("reqs",3),("toks",4),("n_new",5)):
    v=[z[idx] for z in nf]; print(f"non-full rank in 'one' steps: {name} p10 {q(v,.1)} p50 {q(v,.5)} p90 {q(v,.9)} mean {st.mean(v):.1f}")
print("dummy share among non-full:", sum(z[2] for z in nf)/len(nf))
