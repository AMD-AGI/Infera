import pickle,collections,bisect
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
r=1
ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
rt={e['args'].get('correlation'):e for e in ev if e.get('cat')=='cuda_runtime'}
g=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
nc=[e for e in g if e['name'].startswith('nccl')]
py=sorted([e for e in ev if e.get('cat') in('python_function','cpu_op') and e['tid']==426],key=lambda e:e['ts'])
starts=[p['ts'] for p in py]
def stack(t):
    i=bisect.bisect_right(starts,t)
    enc=[p for p in py[max(0,i-3000):i] if p['ts']+p['dur']>=t]
    return [p['name'] for p in enc]
pat=collections.Counter()
for j in list(range(0,6))+[40,41,42,43,81]:
    L=rt[nc[j]['args']['correlation']]
    s=stack(L['ts'])
    s=[x for x in s if any(k in x for k in ('communicat','dp_attention','moe','deepseek','all_gather','reduce','nccl','gather','scatter','Layer','layer','forward','c10d','record'))]
    print('#%d grid %d:'%(j,nc[j]['args']['grid'][0]),' > '.join(x.split('/')[-1][:55] for x in s[-9:]))
for j in range(164):
    L=rt[nc[j]['args']['correlation']]
    s=stack(L['ts']); leaf=[x for x in s if 'dp_attention' in x or 'moe_transport' in x or 'all_gather' in x or 'reduce_scatter' in x or 'gatherv' in x]
    pat[(nc[j]['args']['grid'][0], leaf[-1].split('/')[-1][:70] if leaf else None)]+=1
for k,v in pat.most_common(): print(v,k)
