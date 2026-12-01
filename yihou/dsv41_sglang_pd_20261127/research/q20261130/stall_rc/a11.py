import pickle,statistics as st
T0=5180511592176.014
ev=pickle.load(open('/var/tmp/yihou/ev1.pkl','rb'))
s6=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy') and e['tid']==6],key=lambda e:e['ts'])
idx=[i for i,e in enumerate(s6) if e['name'].startswith('nccl')]
rows=[]
for j in range(1,len(idx)):
    a=s6[idx[j-1]]; b=s6[idx[j]]; p=s6[idx[j]-1]
    interval=(b['ts']-a['ts'])/1e3; gap=(b['ts']-p['ts']-p['dur'])/1e3
    work=(p['ts']+p['dur']-a['ts'])/1e3
    rows.append((j,interval,gap,work,idx[j]-idx[j-1]-1,b['args']['grid'][0]))
for r in rows[:12]+rows[38:46]+rows[78:86]: print('#%d interval %.1f gap %.1f work(prevnccl start->prevkernel end) %.2f ms kernels_between %d grid %d'%r)
iv=[r[1] for r in rows]; gp=[r[2] for r in rows]; wk=[r[3] for r in rows]
print('interval sd %.1f, gap sd %.1f, work median %.2f max %.2f'%(st.pstdev(iv),st.pstdev(gp),st.median(wk),max(wk)))
import math
n=len(gp); mg=st.mean(gp); mw=st.mean(wk)
cov=sum((g-mg)*(w-mw) for g,w in zip(gp,wk))/n
print('corr(gap,work)=%.3f'%(cov/(st.pstdev(gp)*st.pstdev(wk))))
