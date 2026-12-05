import pickle,sys,statistics as st
kern,ann,cpu=pickle.load(open(sys.argv[1],"rb"))
g=[x for x in ann if x[2]=="6" and x[3].startswith("execute_context")]
s0,s1=g[1][0],g[-1][0]; nst=len(g)-2
ks=[k for k in kern if s0<=k[0]<s1]
ag=[];rs=[];
for i,k in enumerate(ks):
    if "nccl" in k[3]:
        prev=[p for p in ks[max(0,i-6):i] if p[2]==k[2]]
        name=prev[-1][3] if prev else ""
        (rs if "quant_kernel" in name and "mxfp4" not in name else ag).append(k[1]-k[0])
print("AG n/step",len(ag)/nst,"median",st.median(ag),"sum/step",sum(ag)/nst/1e3)
print("combine n/step",len(rs)/nst,"median",st.median(rs),"sum/step",sum(rs)/nst/1e3)
# router GEMM duration alone vs overlapped
r=[k for k in ks if k[3].startswith("Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x256")]
sh=[k for k in ks if "bmm_a8w8_mxscale_t128x192x128" in k[3]]
ov=[];al=[]
for x in r:
    o=any(abs(y[0]-x[0])<3 for y in sh)
    (ov if o else al).append(x[1]-x[0])
print("router overlapped",len(ov),st.median(ov) if ov else 0,"alone",len(al),st.median(al) if al else 0)
