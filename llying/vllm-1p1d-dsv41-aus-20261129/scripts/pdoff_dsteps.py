import sys, csv, collections, statistics as st
rows=[]
for f in sys.argv[1:]:
    for line in open(f):
        if not line.startswith('S,'): continue
        p=line.rstrip().split(',')
        try:
            dt=float(p[2]); dummy=int(p[5]); reqs=int(p[6]); toks=int(p[7]); maxq=int(p[8]); nbig=int(p[11]); bigt=int(p[12]); mode=p[17]
        except: continue
        if dummy or reqs<200 or dt<=0 or dt>2000: continue
        rows.append((dt,reqs,toks,maxq,nbig,bigt,mode))
def fit(sel):
    xs=[r[1] for r in sel]; ys=[r[0] for r in sel]
    mx,my=st.mean(xs),st.mean(ys)
    b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs); return my-b*mx,b
full=[r for r in rows if r[6]=='FULL' and r[5]==0]
a,b=fit(full); print(f"FULL no-big: n {len(full)} dt = {a:.1f} + {b:.3f} R")
for name,sel in (("NONE",[r for r in rows if r[6]=='NONE']),("FULL big>0",[r for r in rows if r[6]=='FULL' and r[5]>0])):
    if not sel: continue
    ex=[r[0]-(a+b*r[1]) for r in sel]; bt=[r[5] for r in sel]
    print(f"{name}: n {len(sel)} mean excess dt {st.mean(ex):.1f} ms, mean big_toks {st.mean(bt):.0f}, mean toks {st.mean(r[2] for r in sel):.0f}, mean reqs {st.mean(r[1] for r in sel):.0f}")
    # bin by big toks
    bins=collections.defaultdict(list)
    for r,e in zip(sel,ex): bins[min(4096,(r[5]//512)*512)].append(e)
    for k in sorted(bins): print(f"   big_toks~{k}: n {len(bins[k])} excess {st.mean(bins[k]):.1f} ms")
