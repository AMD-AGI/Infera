import json,sys
recs=[json.loads(l) for l in open(sys.argv[1])]
pr=[r for r in recs if r['metadata'].get('benchmark_phase')=='profiling' and not r['metadata'].get('was_cancelled')]
t0=min(r['metadata']['request_start_ns'] for r in pr); t1=max(r['metadata']['request_end_ns'] for r in pr)
tok=sum(r['metrics'].get('input_sequence_length',{}).get('value',0)+r['metrics'].get('output_sequence_length',{}).get('value',0) for r in pr)
tt=sorted(r['metrics']['time_to_first_token']['value']/1000 for r in pr if 'time_to_first_token' in r['metrics'])
print('n',len(pr),'span_s %.0f'%((t1-t0)/1e9),'tok/s/GPU %.0f'%(tok/((t1-t0)/1e9)/8),'ttft p50 %.2f p90 %.2f'%(tt[len(tt)//2],tt[int(.9*len(tt))]))
