import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
G={}
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    G[r]=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
for r in (1,0):
    s6=[e for e in G[r] if e['tid']==6]
    idx=[i for i,e in enumerate(s6) if e['name'].startswith('ncclDev')]
    print('==== DP',r)
    for j in (0,1,2,3,40,41,42,43,81,82,83):
        i=idx[j]
        print('-- nccl #%d'%j)
        for e in s6[max(0,i-4):i+2]:
            print('   %.6f dur %9.1f us  %s'%(rel(e['ts']),e['dur'],e['name'][:90]), e['args'].get('grid'))
