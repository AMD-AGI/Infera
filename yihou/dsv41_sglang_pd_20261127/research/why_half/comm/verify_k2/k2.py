import gzip,json,glob,sys
fs=sorted(glob.glob('../traces_v3190/*TP-*.trace.json.gz'))
R={}
for f in fs:
    r=int(f.split('-TP-')[1].split('-')[0])
    ev=json.load(gzip.open(f))['traceEvents']
    k=[(e['ts'],e['ts']+e['dur']) for e in ev if e.get('ph')=='X' and e.get('cat')=='kernel' and 'nccl' in e.get('name','').lower()]
    k.sort(); R[r]=k
    print(r,len(k),k[0][0] if k else None)
for r in R: print(r,len(R[r]))
# align by absolute end-times: match calls by nearest end time to rank0
import bisect
base=R[0]
ends={r:[e for s,e in R[r]] for r in R}
# check all ranks have same count; else find offset in call index minimizing end spread
n0=len(base)
off={}
for r in R:
    best=None
    for o in range(-200,201):
        d=[]
        for i in range(0,n0,7):
            j=i+o
            if 0<=j<len(R[r]): d.append(abs(R[r][j][1]-base[i][1]))
        if len(d)>20:
            m=sorted(d)[len(d)//2]
            if best is None or m<best[0]: best=(m,o)
    off[r]=best[1]; print('rank',r,'index offset',best)
# common indices
lo=max(-off[r] for r in R); lo=max(lo,0)
hi=min(len(R[r])-off[r] for r in R); hi=min(hi,n0)
print('common',lo,hi,hi-lo)
rows=[]
for i in range(lo,hi):
    d=[(R[r][i+off[r]][1]-R[r][i+off[r]][0])/1e3 for r in sorted(R)]
    e=[R[r][i+off[r]][1]/1e3 for r in sorted(R)]
    rows.append((i,d,max(e)-min(e)))
json.dump({'rows':rows},open('verify_k2/rows.json','w'))
