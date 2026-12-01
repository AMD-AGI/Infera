import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
for r in (1,0):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    fl=[e for e in ev if e.get('ph') in('s','f')]
    print('DP',r,'flow sample',fl[0],fl[-1])
    by=collections.defaultdict(list)
    for e in fl: by[e['id']].append(e)
    c=collections.Counter(tuple(sorted((x['ph'],x['pid'] if isinstance(x['pid'],int) and x['pid']<100 else 'cpu',x['tid']) for x in v)) for v in by.values())
    print(' flow shapes',c.most_common(12))
    g=[e for e in ev if e.get('cat') in('kernel','gpu_memcpy')]
    nc=[e for e in g if e['name'].startswith('ncclDev')]
    # flows ending/starting at nccl kernel ts on pid/tid
    keys={(e['pid'],e['tid'],e['ts']) for e in nc}
    hits=[e for e in fl if (e['pid'],e['tid'],e['ts']) in keys]
    print(' flow events located at nccl kernels:',len(hits),collections.Counter(h['ph'] for h in hits))
    # flows touching streams 5/7 during gaps
