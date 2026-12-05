# closed-loop model of the 1P1D AgentX run (k39), calibrated on F/040-F/060
Z=9.2; PTOK=4990; TOKREQ=125.2e3; OSL=939; AL=2.29
A,B=22.1,0.127           # D step = A + B*R_d (ms), R_d per rank
CAP=32768/0.4766         # P tok/s/rank at full step (c1152, ctx 0.87M)
t0,k=3.58,0.172          # client TTFT = t0 + k*rho/(1-rho)
def solve(c,ps=1.0,ds=1.0,dfix=0.0):
    cap=CAP/ps; q=20.0
    for _ in range(4000):
        rho=q*PTOK/(2*cap)
        if rho>=0.999: rho=0.999
        ttft=t0+k*rho/(1-rho)
        # decode latency with R_d feedback
        R=300
        for _ in range(50):
            step=(A+B*R)*ds-dfix
            dl=OSL*step/AL/1e3
            R=q*dl/2
        C=Z+ttft+dl
        qn=c/C
        q=0.9*q+0.1*qn
    return q, q*TOKREQ/4, ttft, dl, R, rho
import sys
print("calib:")
for c in (1024,1088,1152):
    q,T,tt,dl,R,rho=solve(c); print(f" c{c}: QPS {q:.2f} T {T/1e3:.0f}k TTFT {tt:.2f} Dlat {dl:.2f} R_d {R:.0f} rho {rho:.3f}")
base={c:solve(c)[1] for c in (1152,1216,1280,1344)}
for lab,ps,ds in [("P-5%",.95,1),("P-10%",.90,1),("P-15%",.85,1),("D-5%",1,.95),("D-10%",1,.90),("P-10%+D-10%",.9,.9)]:
    out=[]
    for c in (1152,1216,1280,1344,1472):
        q,T,tt,dl,R,rho=solve(c,ps,ds); out.append(f"c{c}: {100*(T/base.get(c,solve(c)[1])-1):+.1f}%/{T/1e3:.0f}k R{R:.0f} ttft{tt:.1f}")
    print(lab," | ".join(out))
print("baseline T(c):"," ".join(f"c{c}:{solve(c)[1]/1e3:.0f}k(R{solve(c)[4]:.0f},rho{solve(c)[5]:.3f},ttft{solve(c)[2]:.1f})" for c in (1152,1216,1280,1344,1472)))
