import pickle,sys
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
a6=[x for x in ann if x[2]=="6"]
a=a6[2]
ks=[k for k in kern if a[0]<=k[0]<=a[1] and k[2]=="6"]
for k in ks:
    n=k[3]
    if any(s in n for s in ("topkGatingSoftplus","mega_mhc","mhc_pre","hc_prenorm","sparse_mla","hc_collapse","rms")):
        print(f"{(k[0]-a[0])/1e3:8.2f} {(k[1]-k[0])/1e3:6.3f} {n[:70]}")
