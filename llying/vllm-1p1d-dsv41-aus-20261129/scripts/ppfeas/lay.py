import pickle,sys,collections
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
a6=[x for x in ann if x[2]=="6"]
for si,a in enumerate(a6[1:12],1):
    ks=[k for k in kern if a[0]<=k[0]<=a[1] and k[2]=="6"]
    names=collections.Counter()
    for k in ks:
        n=k[3]
        for key in ("topkGatingSoftplus","mega_mhc","mhc_pre","hc_prenorm","sparse_mla","lm_head","indexer","logits","topk"):
            if key in n: names[key]+=1
    print(si, round((a[1]-a[0])/1e3,1), dict(names))
