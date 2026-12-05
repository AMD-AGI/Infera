Z=9.2; PTOK=4990; TOKREQ=125.2e3; OSL=939; AL=2.29
A,B=22.1,0.127; CAP=32768/0.4766; RMAX=395
def ttft_fn(m,rho,q,ps):
    if m=="pole": return 3.58+0.172*min(rho,.995)/(1-min(rho,.995))
    # linear in rho calibrated on F/040-060 (rho .890->.955 : 4.70->7.23), hard wall at rho .985
    t=4.70+(rho-0.890)*(7.23-4.70)/(0.955-0.890)
    if rho>0.985: t+= (rho-0.985)*2000
    return max(t,2.5)
def solve(c,ps=1,ds=1,m="pole"):
    cap=CAP/ps; q=20.0
    for _ in range(3000):
        rho=q*PTOK/(2*cap); tt=ttft_fn(m,rho,q,ps)
        R=300
        for _ in range(40):
            dl=OSL*(A+B*R)*ds/AL/1e3; R=q*dl/2
        q=0.95*q+0.05*c/(Z+tt+dl)
    return q*TOKREQ/4,R,tt,rho
for m in ("pole","lin"):
    print("== TTFT model",m)
    b1152=solve(1152,m=m)[0]
    def best(ps,ds):
        bt=None
        for c in range(1024,1700,32):
            T,R,tt,rho=solve(c,ps,ds,m)
            if R<=RMAX and (bt is None or T>bt[0]): bt=(T,c,R,tt)
        return bt
    B0=best(1,1)
    print(f" base c1152 {b1152/1e3:.0f}k; best(R<={RMAX}) {B0[0]/1e3:.0f}k @c{B0[1]} R{B0[2]:.0f} ttft{B0[3]:.1f}")
    for lab,ps,ds in [("P-5%",.95,1),("P-10%",.9,1),("P-20%",.8,1),("D-5%",1,.95),("D-10%",1,.9),("P-5%,D-5%",.95,.95),("P-10%,D-10%",.9,.9)]:
        T=solve(1152,ps,ds,m)[0]; bb=best(ps,ds)
        print(f" {lab:12s} @c1152 {100*(T/b1152-1):+5.1f}%   best {100*(bb[0]/B0[0]-1):+5.1f}% @c{bb[1]} R{bb[2]:.0f} ttft{bb[3]:.1f}")
print("\n=== candidates (ps, ds)")
C=[("1 D combine/GEMM2 overlap",1,.964),("1 lo",1,.971),("1 hi",1,.957),("2 P shexp head",.977,1),("3 P 48k",.945,1),("4 mHC both",.964,.971),("5 dense GEMM tune",.977,.99),("6 P PP2",.83,1),("1+3",.945,.964),("1+2+3",.923,.964),("1+3+4",.911,.936),("6+1+4",.80,.936)]
for m in ("pole","lin"):
    b1152=solve(1152,m=m)[0]
    def best(ps,ds):
        bt=None
        for c in range(1024,1700,32):
            T,R,tt,rho=solve(c,ps,ds,m)
            if R<=RMAX and (bt is None or T>bt[0]): bt=(T,c,R,tt)
        return bt
    B0=best(1,1)
    for lab,ps,ds in C:
        T=solve(1152,ps,ds,m)[0]; T2=solve(1280,ps,ds,m)[0]; bb=best(ps,ds)
        print(f" {m:4s} {lab:28s} c1152 {100*(T/b1152-1):+5.1f}%  c1280 {100*(T2/solve(1280,m=m)[0]-1):+5.1f}%  bestR<=395 {100*(bb[0]/B0[0]-1):+5.1f}% @c{bb[1]} ttft{bb[3]:.1f}")
