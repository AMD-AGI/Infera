import pickle,collections
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    print('==== DP',r)
    for e in ev:
        if e.get('ph') in ('M','i') or e.get('cat') in ('Trace','user_annotation','gpu_user_annotation'):
            print({k:e.get(k) for k in ('ph','cat','name','pid','tid','ts','dur','args') if k in e})
    ks=[e for e in ev if e.get('cat') in('kernel','gpu_memcpy')]
    print(collections.Counter((e['pid'],e['tid']) for e in ks))
    rt=[e for e in ev if e.get('cat')=='cuda_runtime']
    print(collections.Counter((e['pid'],e['tid']) for e in rt))
    print(collections.Counter(e['name'] for e in rt).most_common(40))
    k0=min(ks,key=lambda e:e['ts']); print('first gpu',k0['ts'],k0['name'][:60]); print('last gpu',max(e['ts']+e['dur'] for e in ks))
    print('first cpu',min(e['ts'] for e in ev if e.get('ph')=='X' and e.get('cat')=='python_function'))
