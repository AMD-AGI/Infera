import json, re
p='/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/agentx-c640/result/conc_640/aiperf_artifacts/server_metrics_export.json'
d=json.load(open(p))
pat=re.compile(r'kv_cache_usage|num_requests_running|num_requests_waiting|prefix_cache|kv_fetch|umbp|prompt_tokens_cached|prompt_tokens_by_source|mooncake_xfer|mooncake_bytes|preempt|engine_kv_cache')
for phase in ('warmup_metrics','metrics'):
    print('=====',phase)
    m=d.get(phase) or {}
    for name in sorted(m):
        if not pat.search(name): continue
        for s in m[name].get('series',[]):
            ep=s.get('endpoint_url','')[-14:]
            lab={k:v for k,v in (s.get('labels') or {}).items() if k in('engine','reason','stage','source','operation','disagg_mode','worker_id')}
            st=s.get('stats',{})
            keep={k:st[k] for k in ('avg','p50','p90','max','total','count','sum','rate') if k in st}
            print(name,ep,lab,{k:(round(v,4) if isinstance(v,float) else v) for k,v in keep.items()})
    if phase=='warmup_metrics': print('keys sample', list(m.keys())[:5])
