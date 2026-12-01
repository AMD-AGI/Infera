import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
for r in (1,0):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    main=426 if r else 425
    rt=sorted([e for e in ev if e.get('cat')=='cuda_runtime'],key=lambda e:e['ts'])
    cpu=sorted([e for e in ev if e.get('cat')=='cpu_op' and e['tid']==main],key=lambda e:e['ts'])
    bycorr={e['args'].get('correlation'):e for e in rt}
    g=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
    kbc={e['args'].get('correlation'):e for e in g}
    nc=[e for e in g if e['name'].startswith('ncclDev')]
    print('==== DP',r)
    for j in (1,2,41):
        L=bycorr[nc[j]['args']['correlation']]
        i=rt.index(L)
        print('-- nccl #%d launch at %.6f'%(j,rel(L['ts'])))
        for e in rt[i-14:i+3]:
            k=kbc.get(e['args'].get('correlation'))
            print('   %.6f %7.1fus %-28s -> %s'%(rel(e['ts']),e['dur'],e['name'], (k['name'][:50]+' s%d'%k['tid']) if k else ''))
        # cpu ops enclosing
        enc=[c for c in cpu if c['ts']<=L['ts']<=c['ts']+c['dur']]
        print('   enclosing cpu_ops:',[c['name'] for c in enc])
