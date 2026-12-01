import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
for r in (1,0):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    rt=sorted([e for e in ev if e.get('cat')=='cuda_runtime'],key=lambda e:e['ts'])
    g={e['args'].get('correlation'):e for e in ev if e.get('cat') in('kernel','gpu_memcpy')}
    print('=== DP',r)
    for e in rt:
        if e['dur']>1000 or e['name'] in('hipStreamWaitEvent','hipEventSynchronize','hipMemcpyWithStream','hipDeviceSynchronize','hipMalloc'):
            k=g.get(e['args'].get('correlation'))
            print('  %.6f %12.1fus tid%d %-22s %s'%(rel(e['ts']),e['dur'],e['tid'],e['name'],('-> s%d %s %.6f'%(k['tid'],k['name'][:30],rel(k['ts']))) if k else ''))
    # python stack enclosing the long calls
    py=[e for e in ev if e.get('cat')=='python_function' and e['tid']==(426 if r else 425)]
    for e in rt:
        if e['dur']>1e6:
            enc=sorted([p for p in py if p['ts']<=e['ts'] and p['ts']+p['dur']>=e['ts']+e['dur']],key=lambda p:p['ts'])
            print('  stack for %.3f:'%rel(e['ts']),' <- '.join(p['name'][:60] for p in enc[::-1][:8]))
