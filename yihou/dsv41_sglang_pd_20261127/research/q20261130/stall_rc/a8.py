import pickle,collections,statistics as st
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
G={};EV={}
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb')); EV[r]=ev
    G[r]=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
s6=[e for e in G[1] if e['tid']==6]
gaps=[]
for a,b in zip(s6,s6[1:]):
    gp=b['ts']-(a['ts']+a['dur'])
    if gp>1e5: gaps.append((a['ts']+a['dur'],b['ts'],gp,a,b))
print('DP1 gaps',len(gaps),'all before nccl:',all(b['name'].startswith('nccl') for *_,b in gaps))
d=[x[2]/1e3 for x in gaps]
print('gap ms: min %.1f p50 %.1f max %.1f mean %.1f'%(min(d),st.median(d),max(d),st.mean(d)))
print('first 20:',['%.0f'%x for x in d[:20]])
print('step1 mean %.1f step2 mean %.1f'%(st.mean(d[:82]),st.mean(d[82:])))
# gap by collective position-in-step & type
pos=collections.defaultdict(list)
for i,x in enumerate(d): pos[i%82].append(x)
# gpu events from any stream on DP1/DP0 overlapping gaps
for r in (1,0):
    ov=collections.Counter(); ovl=[]
    for s,e,gp,a,b in gaps:
        for k in G[r]:
            if k['ts']<e and k['ts']+k['dur']>s:
                if r==0 and k['name'].startswith('nccl'): continue
                ov[(k['tid'],k['name'][:60])]+=1; ovl.append((rel(s),rel(k['ts']),k['dur'],k['tid'],k['name'][:50]))
    print('DP%d gpu events overlapping DP1 gaps (excluding DP0 nccl):'%r,sum(ov.values()),ov.most_common(20))
    for x in ovl[:30]: print('   gap@%.3f ev@%.6f dur %.1f s%d %s'%x)
# memcpy
for r in (0,1):
    m=[e for e in G[r] if e['cat']=='gpu_memcpy']
    c=collections.Counter((e['tid'],e['name'].split(' (')[0]) for e in m)
    print('DP%d memcpy'%r,c)
    for (tid,n),cnt in c.items():
        x=[e for e in m if e['tid']==tid and e['name'].startswith(n)]
        by=[e['args'].get('bytes',0) for e in x]; du=[e['dur'] for e in x]
        print('   s%d %s n=%d bytes min %d max %d sum %d; dur us max %.1f sum %.1f; bw keys %s'%(tid,n,cnt,min(by),max(by),sum(by),max(du),sum(du),list(x[0]['args'].keys())))
