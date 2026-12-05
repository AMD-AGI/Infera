import pickle,sys,re,collections
sys.path.insert(0,"/tmp/k39")
from p_step_breakdown import CATS
rx=[(c,re.compile(r)) for c,r in CATS]
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
a=[x for x in ann if x[2]=="6"][1:12]
s=collections.Counter(); n=collections.Counter(); comm=collections.defaultdict(list)
for w in a:
    for k in kern:
        if w[0]<=k[0]<=w[1]:
            c=next((c for c,r in rx if r.search(k[3])),"OTHER")
            if k[2]=="2" and not re.search(r"nccl|_dynamic_mxfp4_quant|^quant_kernel|dequant_add",k[3]): c="shared"
            if c=="OTHER": s[k[3][:90]]+=(k[1]-k[0]); n[k[3][:90]]+=1
            if "nccl" in k[3]: comm[w].append(k[1]-k[0])
for x,v in s.most_common(15): print(f"{v/len(a)/1e3:7.2f} ms {n[x]/len(a):6.1f}/step {x}")
import statistics as st
d=[sum(v) for v in comm.values()]; print("nccl per step ms", [round(x/1e3,1) for x in d])
# nccl calls sizes by duration buckets
allc=[x for v in comm.values() for x in v]
print("nccl calls/step",len(allc)/len(a), "median",st.median(allc), ">500us",sum(1 for x in allc if x>500)/len(a), "sum>500", sum(x for x in allc if x>500)/len(a)/1e3)
