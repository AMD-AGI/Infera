import pickle,collections
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
for r in (1,0):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    rt=[e for e in ev if e.get('cat')=='cuda_runtime']
    E1=pickle.load(open('/var/tmp/yihou/ev1.pkl','rb')) if r==0 else ev
    s6=sorted([e for e in E1 if e.get('cat') in('kernel','gpu_memcpy') and e['tid']==6],key=lambda e:e['ts'])
    gaps=[(a['ts']+a['dur'],b['ts']) for a,b in zip(s6,s6[1:]) if b['ts']-a['ts']-a['dur']>1e5]
    per=[]
    for i,(s,e) in enumerate(gaps):
        c=[x for x in rt if s<=x['ts']<e or (x['ts']<s and x['ts']+x['dur']>s)]
        per.append((i,len(c),collections.Counter((x['tid'],x['name']) for x in c if x['dur']<1e6).most_common(4), [ (x['name'],'%.3f'%rel(x['ts'])) for x in c if x['dur']>=1e6]))
    nz=[p for p in per if p[1]>1]
    print('DP%d: gaps with runtime calls other than the enclosing long blocking call: %d of %d'%(r,len(nz),len(gaps)))
    for p in nz: print('  gap#%d n=%d %s long=%s'%p)
    print('  example gap#5:',per[5])
