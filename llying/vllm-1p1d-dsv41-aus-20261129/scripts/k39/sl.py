import csv, glob, os, sys, json, statistics as st, datetime
def win(run):
    j=glob.glob(run+"/agentx-c*/result/conc_*/aiperf_artifacts/profile_export_aiperf.json")
    if not j: return None
    d=json.load(open(j[0]))
    def g(k):
        s=json.dumps(d); i=s.find('"%s"'%k); v=s[i:].split('"')[3]
        return datetime.datetime.fromisoformat(v).replace(tzinfo=datetime.timezone.utc).timestamp()
    return g("start_time"), g("end_time")
def load(d,t0,t1):
    rows={}
    for p in sorted(glob.glob(d+"/steps-r*-*.csv")):
        for r in csv.reader(open(p)):
            if not r or r[0]!="S" or len(r)<23: continue
            w=float(r[1])
            if t0<=w<=t1: rows.setdefault(int(r[4]),[]).append(r)
    return rows
def fit(pts):
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]; mx,my=st.mean(xs),st.mean(ys)
    b=sum((x-mx)*(y-my) for x,y in pts)/sum((x-mx)**2 for x in xs); return my-b*mx,b
run=sys.argv[1]; t0,t1=win(run) if len(sys.argv)<4 else (float(sys.argv[2]),float(sys.argv[3]))
print(run.split('/')[-1], "window", t1-t0)
P=load(run+"/steplog-p",t0,t1)
for rk,rs in sorted(P.items()):
    real=[r for r in rs if r[5]=="0" and float(r[2])>0]
    tot=sum(float(r[2]) for r in rs if float(r[2])>0)/1e3
    full=[r for r in real if int(r[7])==32768]
    tf=sum(float(r[2]) for r in full)/1e3
    dtf=[float(r[2]) for r in full]
    nf=[r for r in real if int(r[7])<32768]
    a,b=fit([(int(r[21])/1e6,float(r[2])) for r in full])
    ctx=st.mean(int(r[21])/1e6 for r in full)
    print(f" P r{rk}: steps {len(rs)} real {len(real)} stepped {tot:.0f}s; full {len(full)} ({tf:.0f}s, {100*tf/tot:.0f}% time) dt mean {st.mean(dtf):.1f} p50 {st.median(dtf):.1f} ctx {ctx:.2f}M fit {a:.1f}+{b:.1f}/Mtok; nonfull {len(nf)} mean toks {st.mean(int(r[7]) for r in nf):.0f} dt {st.mean(float(r[2]) for r in nf):.1f}; dummy {sum(1 for r in rs if r[5]!='0')} dummy dt {sum(float(r[2]) for r in rs if r[5]!='0')/1e3:.0f}s; tok/s {sum(int(r[7]) for r in real)/(t1-t0):.0f}; cpu_ms full {st.mean(float(r[3]) for r in full):.0f}")
    # tokens per step histogram
    bins=[0,4096,8192,16384,24576,32767,32769]
    h=[sum(1 for r in real if bins[i]<=int(r[7])<bins[i+1]) for i in range(len(bins)-1)]
    ht=[sum(float(r[2]) for r in real if bins[i]<=int(r[7])<bins[i+1])/1e3 for i in range(len(bins)-1)]
    print("   toks bins",bins, h, [round(x) for x in ht])
D=load(run+"/steplog-d",t0,t1)
for rk,rs in sorted(D.items()):
    real=[r for r in rs if r[5]=="0" and float(r[2])>0 and int(r[13])==0]
    out=[]
    for lo in range(280,460,20):
        v=[float(r[2]) for r in real if lo<=int(r[6])<lo+20]
        out.append(f"{lo}:{st.mean(v):.1f}({len(v)})" if len(v)>50 else f"{lo}:-")
    a,b=fit([(int(r[6]),float(r[2])) for r in real])
    print(f" D r{rk}: decode-only {len(real)} fit {a:.1f}+{b:.4f}*reqs mean reqs {st.mean(int(r[6]) for r in real):.0f} ctx_sum {st.mean(int(r[21]) for r in real)/1e6:.1f}M |", " ".join(out))
