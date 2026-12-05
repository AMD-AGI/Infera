import pickle,sys,statistics as S,collections
rows=collections.defaultdict(list)
for f in sys.argv[1:]:
    kern,ann,cpu=pickle.load(open(f,"rb"))
    a6=[x for x in ann if x[2]=="6"]
    for a in a6[1:12]:
        ks=[k for k in kern if a[0]<=k[0]<=a[1] and k[2]=="6"]
        starts=[]; want=False
        for k in ks:
            if "topkGatingSoftplus" in k[3]: want=True
            elif want and "mega_mhc_kernel" in k[3]: starts.append(k[0]); want=False
        B=[a[0]]+starts[:39]+[a[1]]
        for L in range(40):
            w=[k for k in ks if B[L]<=k[0]<B[L+1]]
            busy=0; end=B[L]
            for k in sorted(w):
                s=max(k[0],end); e=max(k[1],end)
                busy+=e-s; end=e
            # categories
            c=collections.Counter()
            for k in w:
                n=k[3]; d=(k[1]-k[0])/1e3
                if "moe" in n.lower() and ("gemm" in n.lower() or "flydsl" in n.lower() or "mxmoe" in n.lower()): c["moegemm"]+=d
                elif "sparse_mla" in n: c["smla"]+=d
                elif "mega_mhc" in n or "mhc" in n: c["mhc"]+=d
                elif "logits" in n or "topk" in n.lower() and "Gating" not in n: c["idx"]+=d
            rows[L].append(((B[L+1]-B[L])/1e3, busy/1e3, c))
for L in range(40):
    r=rows[L]
    wall=S.mean(x[0] for x in r); busy=S.mean(x[1] for x in r)
    cats={k:round(S.mean(x[2].get(k,0) for x in r),2) for k in ("moegemm","smla","mhc","idx")}
    print(f"L{L:2d} wall {wall:6.2f} busy {busy:6.2f} idle {wall-busy:5.2f} {cats}")
