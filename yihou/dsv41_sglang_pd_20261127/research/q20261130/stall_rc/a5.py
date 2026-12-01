import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
G={};R={}
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    G[r]=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
def short(n): return n[:70]
c0=collections.Counter(short(e['name']) for e in G[0] if e['tid']==6)
c1=collections.Counter(short(e['name']) for e in G[1] if e['tid']==6)
print('stream6 name count diffs (dp0,dp1):')
for k in sorted(set(c0)|set(c1)):
    if c0[k]!=c1[k]: print('  ',c0[k],c1[k],k)
for tid in (5,7):
    c0=collections.Counter(short(e['name']) for e in G[0] if e['tid']==tid)
    c1=collections.Counter(short(e['name']) for e in G[1] if e['tid']==tid)
    print('stream',tid,'dp0',dict(c0)); print('stream',tid,'dp1',dict(c1))
