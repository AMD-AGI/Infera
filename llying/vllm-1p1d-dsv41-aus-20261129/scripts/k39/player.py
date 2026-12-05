import pickle,sys
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
st=int(sys.argv[2]); L=int(sys.argv[3])
a=[x for x in ann if x[2]=="6"][st]
ks=[k for k in kern if a[0]<=k[0]<=a[1]+5000]
tops=[i for i,k in enumerate(ks) if "topkGatingSoftplus" in k[3]]
i0=tops[L]-12; i1=tops[L+1]+2
for k in ks[i0:i1]:
    print(f"{(k[0]-a[0])/1e3:8.2f} {(k[1]-k[0])/1e3:6.3f} q{k[2]} {k[3][:100]}")
