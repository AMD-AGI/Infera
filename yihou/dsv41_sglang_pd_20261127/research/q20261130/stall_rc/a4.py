import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    rt=sorted([e for e in ev if e.get('cat')=='cuda_runtime'],key=lambda e:e['ts'])
    bycorr={e['args'].get('correlation'):e for e in rt}
    g=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
    nc=[e for e in g if e['name'].startswith('ncclDev')]
    print('=== DP',r,'runtime names:',collections.Counter(e['name'] for e in rt).most_common())
    print(' non-main runtime:',[(e['tid'],e['name'],'%.3f'%rel(e['ts']),e['dur']) for e in rt if e['tid']!=ev[0].get('pid') and e['tid'] not in (425,426)])
    L=[bycorr.get(k['args']['correlation']) for k in nc]
    print(' nccl launch api',collections.Counter(x['name'] if x else None for x in L))
    lag=[(k['ts']-l['ts'])/1e6 for k,l in zip(nc,L)]
    print(' launch->start lag s: first10',['%.3f'%x for x in lag[:10]],'min %.3f max %.3f'%(min(lag),max(lag)))
    # API calls between consecutive nccl launches, aggregated
    agg=collections.Counter()
    for i in range(len(L)-1):
        a,b=L[i]['ts'],L[i+1]['ts']
        for e in rt:
            if a<e['ts']<b: agg[e['name']]+=1
    print(' calls between consecutive nccl launches (total over 163 intervals):',agg.most_common())
