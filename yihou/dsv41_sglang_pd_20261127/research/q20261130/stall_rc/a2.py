import pickle,collections
T0=5180511592176.014
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    g=sorted([e for e in ev if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts'])
    print('==== DP',r)
    for tid in (5,6,7):
        s=[e for e in g if e['tid']==tid]
        print(' stream',tid,len(s),'first %.3f last_end %.3f busy %.3f s'%((s[0]['ts']-T0)/1e6,(max(e['ts']+e['dur'] for e in s)-T0)/1e6,sum(e['dur'] for e in s)/1e6))
    nc=[e for e in g if 'nccl' in e['name'].lower() or 'rccl' in e['name'].lower()]
    print(' nccl',len(nc),collections.Counter(e['name'][:50] for e in nc), collections.Counter(e['tid'] for e in nc))
    d=[e['dur'] for e in nc]; d.sort(); print(' nccl dur us min/med/max',d[0],d[len(d)//2],d[-1], 'sum s',sum(d)/1e6)
    # timeline of stream 6 gaps > 100ms
    s6=[e for e in g if e['tid']==6]
    gaps=[]
    for a,b in zip(s6,s6[1:]):
        gp=b['ts']-(a['ts']+a['dur'])
        if gp>1e5: gaps.append((a,b,gp))
    print(' s6 gaps>100ms',len(gaps),'sum s %.3f'%(sum(x[2] for x in gaps)/1e6))
    print(collections.Counter((a['name'][:40],b['name'][:40]) for a,b,_ in gaps).most_common(8))
    # longest kernels
    for e in sorted(g,key=lambda e:-e['dur'])[:5]: print('  long',e['tid'],'%.3f'%((e['ts']-T0)/1e6),e['dur'],e['name'][:60])
