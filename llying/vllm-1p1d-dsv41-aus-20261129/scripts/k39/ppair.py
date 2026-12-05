import csv,glob,sys,json,datetime,statistics as st
def win(run):
    j=glob.glob(run+"/agentx-c*/result/conc_*/aiperf_artifacts/profile_export_aiperf.json")[0]
    s=open(j).read()
    def g(k):
        i=s.find('"%s"'%k); v=s[i:].split('"')[3]
        return datetime.datetime.fromisoformat(v).replace(tzinfo=datetime.timezone.utc).timestamp()
    return g("start_time"),g("end_time")
run=sys.argv[1]; t0,t1=win(run)
R={}
for p in glob.glob(run+"/steplog-p/steps-r*-*.csv"):
    for r in csv.reader(open(p)):
        if r and r[0]=="S" and len(r)>=23 and t0<=float(r[1])<=t1:
            R.setdefault(int(r[4]),[]).append((float(r[1]),float(r[2]),int(r[7]) if r[5]=="0" else 0,int(r[21]),int(r[6])))
a=sorted(R[0]); b=sorted(R[1])
# pair by nearest wall time
j=0; pairs=[]
for x in a:
    while j+1<len(b) and abs(b[j+1][0]-x[0])<abs(b[j][0]-x[0]): j+=1
    if abs(b[j][0]-x[0])<0.15: pairs.append((x,b[j]))
F=32768
cls={"both full":[0,0,0],"one full, other partial":[0,0,0],"both partial":[0,0,0]}
for x,y in pairs:
    dt=(x[1]+y[1])/2e3
    nf=(x[2]==F)+(y[2]==F)
    k="both full" if nf==2 else ("one full, other partial" if nf==1 else "both partial")
    cls[k][0]+=1; cls[k][1]+=dt; cls[k][2]+=x[2]+y[2]
tot=sum(v[1] for v in cls.values())
print(run.split("/")[-1][:25],"paired",len(pairs),"of",len(a),"time",round(tot))
for k,v in cls.items():
    print(f"  {k:26s} steps {v[0]:5d} time {v[1]:6.0f}s ({100*v[1]/tot:4.1f}%) tok-fill {100*v[2]/(2*F*max(v[0],1)):5.1f}%")
alltok=sum(x[2]+y[2] for x,y in pairs); print(f"  overall fill {100*alltok/(2*F*len(pairs)):.1f}%  lost-capacity(time-weighted) {100*(1- sum((x[2]+y[2])/(2*F)*(x[1]+y[1])/2 for x,y in pairs)/1e3/tot):.1f}%")
# partial-step dt vs max toks
bins=[(0,4096),(4096,8192),(8192,16384),(16384,24576),(24576,32768),(32768,32769)]
for lo,hi in bins:
    v=[(x[1]+y[1])/2 for x,y in pairs if lo<=max(x[2],y[2])<hi]
    if v: print(f"   max-rank toks [{lo},{hi}) n {len(v)} dt {st.mean(v):.0f}")
