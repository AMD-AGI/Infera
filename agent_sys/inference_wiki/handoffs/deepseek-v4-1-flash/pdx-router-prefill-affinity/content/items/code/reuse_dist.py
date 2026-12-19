# LRU reuse distance (tokens) per request, keyed by x_correlation_id (= X-SMG-Routing-Key, one per lane-conversation); includes warmup records (they populate caches too).
import json,sys,collections,bisect
def q(a,p): a=sorted(a); return a[int(p*(len(a)-1))]
for name,d in [('r57','raw/RUN_REF-c768'),('n3','raw/RUN_FIX-c768')]:
    R=[]
    for l in open(d+'/bench/aiperf_artifacts/profile_export.jsonl'):
        x=json.loads(l); m=x['metadata']
        R.append((m['request_start_ns'],m['x_correlation_id'],x['metrics'].get('input_sequence_length',{}).get('value',0),m.get('benchmark_phase')))
    R.sort()
    # OrderedDict LRU: conv -> size; distance = sum sizes of convs more recent than conv's last access
    lru=collections.OrderedDict(); dist=[]; total=0
    for t,c,isl,ph in R:
        if c in lru:
            # sum sizes after c
            s=0; found=False
            for k in reversed(lru):
                if k==c: found=True; break
                s+=lru[k]
            if ph=='profiling': dist.append((s,isl))
            total-=lru.pop(c)
        else:
            if ph=='profiling': dist.append((float('inf'),isl))
        lru[c]=isl; total+=isl
    n=len(dist); w=sum(i for _,i in dist)
    print(name,'profiling reqs',n,'first-seen (no prior turn) %.3f'%(sum(1 for s,_ in dist if s==float('inf'))/n), 'distinct convs in LRU at end',len(lru),'sum latest ISL %.3gM'%(total/1e6))
    for B in [20e6,40e6,67e6/3.5*4/4*1,72e6,90e6,146e6,220e6,365e6]:
        f=sum(1 for s,_ in dist if s!=float('inf') and s>B)/n; fw=sum(i for s,i in dist if s!=float('inf') and s>B)/w
        print('   distance > %6.1fM tok: req frac %.3f  ISL-weighted %.3f'%(B/1e6,f,fw))
