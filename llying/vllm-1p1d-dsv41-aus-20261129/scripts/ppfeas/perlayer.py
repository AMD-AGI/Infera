import pickle,sys,statistics as S
res=[]
for f in sys.argv[1:]:
    kern,ann,cpu=pickle.load(open(f,"rb"))
    a6=[x for x in ann if x[2]=="6"]
    for a in a6[1:12]:
        ks=[k for k in kern if a[0]<=k[0]<=a[1] and k[2]=="6"]
        starts=[]; want=False
        for k in ks:
            if "topkGatingSoftplus" in k[3]: want=True
            elif want and "mega_mhc_kernel" in k[3]: starts.append(k[0]); want=False
        starts=starts[:39]
        if len(starts)!=39: print("skip",f,len(starts)); continue
        B=[a[0]]+starts+[a[1]]
        res.append([(B[i+1]-B[i])/1e3 for i in range(40)])
print("steps",len(res))
med=[S.median(r[i] for r in res) for i in range(40)]
mean=[S.mean(r[i] for r in res) for i in range(40)]
tot=S.mean(sum(r) for r in res)
print("total mean %.1f"%tot)
cum=0
for i in range(40):
    cum+=mean[i]
    print(f"L{i:2d} med {med[i]:6.2f} mean {mean[i]:6.2f} cum {cum:7.1f}")
