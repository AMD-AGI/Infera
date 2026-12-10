import json,sys
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))] if v else float('nan')
for t in sys.argv[1:]:
    recs=[json.loads(l) for l in open(f'/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/{t}/bench/aiperf_artifacts/profile_export.jsonl')]
    recs.sort(key=lambda r:r['metadata']['request_start_ns'])
    seen=set(); g={'new':[],'cont':[]}; gin={'new':[],'cont':[]}
    for r in recs:
        m=r['metadata']; c=m['x_correlation_id']; kind='cont' if c in seen else 'new'; seen.add(c)
        if m.get('benchmark_phase')!='profiling' or m.get('was_cancelled') or 'time_to_first_token' not in r.get('metrics',{}): continue
        g[kind].append(r['metrics']['time_to_first_token']['value']/1000)
        gin[kind].append(r['metrics'].get('input_sequence_length',{}).get('value',0))
    for k in g:
        v=g[k]; print(t,k,'n=%d p50 %.2f p90 %.2f p95 %.2f p99 %.2f mean %.2f isl_mean %.0f'%(len(v),q(v,.5),q(v,.9),q(v,.95),q(v,.99),sum(v)/len(v),sum(gin[k])/max(1,len(gin[k]))))
