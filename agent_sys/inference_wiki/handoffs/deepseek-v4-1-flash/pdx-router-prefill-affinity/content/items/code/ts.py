import re,json,sys,collections,datetime as dt,glob,os
RUNS=dict(ref='RUN_REF', fix='RUN_FIX')  # run dir names under raw/: <run>/{p0,p1,d0}/server.log, <run>-c768/bench/aiperf_artifacts/profile_export.jsonl
WIN={}
for k,d in RUNS.items():
    f=f'raw/{d}-c768/bench/aiperf_artifacts/profile_export.jsonl'
    if os.path.exists(f):
        t0=1e30;t1=0
        for l in open(f):
            m=json.loads(l)['metadata']
            if m.get('benchmark_phase')!='profiling': continue
            t0=min(t0,m['credit_issued_ns']);t1=max(t1,m['request_end_ns'])
        WIN[k]=(dt.datetime.utcfromtimestamp(t0/1e9),dt.datetime.utcfromtimestamp(t1/1e9))
json.dump({k:[str(a),str(b)] for k,(a,b) in WIN.items()},open('windows.json','w'))
num=lambda s:float(s)
def parse(f):
    out=[]
    for l in open(f,errors='replace'):
        m=re.match(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d+)?.*?\] (Prefill|Decode) batch,(.*)',l)
        if not m: continue
        t=dt.datetime.strptime(m.group(1),'%Y-%m-%d %H:%M:%S')
        kv={}
        for p in m.group(4).split(','):
            if ':' in p:
                a,b=p.rsplit(':',1)
                try: kv[a.strip()]=float(b)
                except: pass
        out.append((t,m.group(2) or 'DP0',m.group(3),kv))
    return out
