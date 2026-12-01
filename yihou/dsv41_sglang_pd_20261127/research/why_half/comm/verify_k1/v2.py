import gzip,json,glob
fs=sorted(glob.glob('/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/research/why_half/traces_v3190/*TP-*.trace.json.gz'))
tot={'pre':[], 'odd':[], 'even':[], 'tail':[]}
for f in fs:
    ev=json.load(gzip.open(f))['traceEvents']
    gs=sorted([e for e in ev if e.get('ph')=='X' and e.get('cat')=='gpu_user_annotation' and str(e.get('name','')).startswith('step[')],key=lambda e:e['ts'])
    k=sorted([e for e in ev if e.get('ph')=='X' and e.get('cat')=='kernel' and 'ncclDevKernel' in e['name']],key=lambda e:e['ts'])
    sel=[s for s in gs if 505e3<s['dur']<525e3]
    print(f[-40:], len(sel))
    for s in sel:
        c=[e['dur']/1e3 for e in k if s['ts']<=e['ts']<s['ts']+s['dur']]
        tot['pre'].append(c[0]); tot['odd'].append(sum(c[1:41:2])); tot['even'].append(sum(c[2:41:2])); tot['tail'].append(sum(c[41:]))
        if s is sel[0]: print('  sizes', [round(x,2) for x in c[:6]], [round(x,3) for x in c[40:46]])
for x,v in tot.items(): print(x, round(sum(v)/len(v),2), len(v))
