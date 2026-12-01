import re, statistics as st
base='/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/'
rx=re.compile(r'(\d\d-\d\d \d\d:\d\d:\d\d).*?Avg prompt tput: ([\d.]+) toks/s, Avg generation tput: ([\d.]+) toks/s, Reqs Running: (\d+), Waiting: (\d+).*?GPU KV cache used: ([\d.]+)%(?:, Prefix cache hit rate: ([\d.]+)%)?(?:, External prefix cache hit rate: ([\d.]+)%)?')
ansi=re.compile(r'\x1b\[[0-9;]*m')
def ph(t):
    hms=t[6:]
    if hms<'16:31:04': return '0pre'
    if hms<'17:07:35': return '1warmup'
    if hms<'18:08:15': return '2profiling'
    return '3drain'
for f in ('prefill.log','decode.log'):
    rows={}
    first=last=None; n=0
    for line in open(base+f,errors='replace'):
        line=ansi.sub('',line)
        m=rx.search(line)
        if not m: continue
        n+=1
        t=m.group(1); first=first or t; last=t
        rows.setdefault(ph(t),[]).append([float(x) if x else float('nan') for x in m.groups()[1:]])
    print('##',f,'lines',n,'first',first,'last',last)
    names=['prompt_tps','gen_tps','running','waiting','kv_used%','prefix_hit%','ext_hit%']
    for p in sorted(rows):
        R=rows[p]
        out=[]
        for i,nm in enumerate(names):
            v=[r[i] for r in R if r[i]==r[i]]
            if v: out.append(f'{nm} mean {st.mean(v):.1f} p50 {st.median(v):.1f} max {max(v):.1f}')
        print(p,'n',len(R),' | '.join(out))
for f in ('prefill.log',):
    c=0
    for line in open(base+f,errors='replace'):
        if 'refused' in line or 'timed-out' in line:
            c+=1
            if c<=3 or c%200==0: print(line[:220].rstrip())
    print('refused/timed-out lines',c)
