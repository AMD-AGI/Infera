import pickle,sys
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
a=[x for x in ann if x[2]=="6"][1:12]
op=0;first=[];big=[]
for w in a:
    ks=[k for k in kern if w[0]<=k[0]<=w[1]]
    op+=sum(k[1]-k[0] for k in ks if "gemm_a8w8_mxscale_bpreshuffle_wave8" in k[3])
    nc=[k for k in ks if "nccl" in k[3]]
    first.append(round((nc[0][1]-nc[0][0])/1e3,2))
    big.append(round(max(k[1]-k[0] for k in nc)/1e3,2))
print("opus wo_a ms/step",op/len(a)/1e3,"first nccl ms",first,"max nccl",big)
