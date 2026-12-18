exec(open('ts.py').read())
import statistics as st
SKIP=int(sys.argv[1]) if len(sys.argv)>1 else 360
def mean(a): return st.mean(a) if a else float('nan')
for k,d in RUNS.items():
    a,b=WIN[k]; a=a+dt.timedelta(seconds=SKIP); T=(b-a).total_seconds()
    print(f'##### {k} window {a:%H:%M:%S}-{b:%H:%M:%S} ({T:.0f}s)')
    for e in ['p0','p1','d0']:
        L=[x for x in parse(f'raw/{d}/{e}/server.log') if a<=x[0]<=b]
        if e.startswith('p'):
            P=[x[3] for x in L if x[2]=='Prefill']
            new=sum(x.get('#new-token',0) for x in P); cached=sum(x.get('#cached-token',0) for x in P)
            byt=collections.defaultdict(list)
            for t,dp,_,kv in L: byt[(t,dp)].append(kv)
            print(f' {e}: batches {len(P)}  computed new-token/s {new/T:,.0f}  cached-token/s {cached/T:,.0f}  hit {cached/(new+cached+1e-9):.3f}'
                  f"  queue-req {mean([x.get('#queue-req',0) for x in P]):.1f}  pending-token {mean([x.get('#pending-token',0) for x in P]):,.0f}"
                  f"  bootstrap {mean([x.get('#bootstrap-req',0) for x in P]):.1f}  inflight {mean([x.get('#inflight-req',0) for x in P]):.1f}"
                  f"  new-seq/batch {mean([x.get('#new-seq',0) for x in P]):.2f}  new-token/batch {mean([x.get('#new-token',0) for x in P]):,.0f}  log-input-tput {mean([x.get('input throughput (token/s)',0) for x in P]):,.0f}")
        else:
            D=[x[3] for x in L if x[2]=='Decode']
            print(f' d0: lines {len(D)}  running/rank {mean([x.get("#running-req",0) for x in D]):.1f}  transfer/rank {mean([x.get("#transfer-req",0) for x in D]):.1f}'
                  f'  prealloc/rank {mean([x.get("#prealloc-req",0) for x in D]):.1f}  queue/rank {mean([x.get("#queue-req",0) for x in D]):.1f}  retracted {mean([x.get("#retracted-req",0) for x in D]):.2f}'
                  f'  full-usage {mean([x.get("full token usage",0) for x in D]):.2f}  prealloc-usage {mean([x.get("pre-allocated usage",0) for x in D]):.2f}'
                  f'  gen tput/rank {mean([x.get("gen throughput (token/s)",0) for x in D]):,.0f}  accept len {mean([x.get("accept len",0) for x in D]):.2f}')
