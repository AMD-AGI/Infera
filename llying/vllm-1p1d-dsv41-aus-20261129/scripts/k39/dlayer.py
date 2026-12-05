import pickle,sys
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
ga=[a for a in ann if a[2]=="6" and a[3].startswith("execute_context")]
print(len(ga), [ (round((a[1]-a[0])/1e3,1), a[3][:45]) for a in ga[:6]])
s,e=ga[5][0],ga[6][0]
ks=[k for k in kern if s<=k[0]<e]
t0=s
# print kernels between the 5th and 6th router topk
idx=[i for i,k in enumerate(ks) if "_dsv4_topk" in k[3]]
a,b=idx[5]-40,idx[6]+5
for k in ks[a:b]:
    print(f"{(k[0]-t0)/1e3:8.3f} {(k[1]-k[0]):7.1f} q{k[2]} {k[3][:110]}")
