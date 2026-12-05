import re, sys, collections
ansi = re.compile(r'\x1b\[[0-9;]*m')
pat = re.compile(r'^(\S+)\s+INFO infera_router::policy: pick .*?role=(\w+) .*?picked=(\S+) cache_hits=(\d+) request_blocks=(\d+) active_blocks=(\d+)')
ab = collections.defaultdict(list); hitfrac=[]; prevrank={}; 
for line in open(sys.argv[1], errors='replace'):
    if 'pick' not in line: continue
    m = pat.match(ansi.sub('', line))
    if not m: continue
    ts, role, picked, h, rb, a = m.groups()
    if ts < '2026-12-05T13:13:25' or ts > '2026-12-05T14:13:25': continue
    if role == 'Prefill':
        ab[picked].append(int(a))
        if int(rb)>50: hitfrac.append(int(h)/int(rb))
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))]
for k,v in ab.items(): print(k, 'n',len(v),'active_blocks p10/p50/p90', q(v,.1), q(v,.5), q(v,.9))
print('gpu hit fraction p10/p25/p50/p75', [round(q(hitfrac,p),3) for p in (.1,.25,.5,.75)], 'zero-hit share', sum(x==0 for x in hitfrac)/len(hitfrac))
