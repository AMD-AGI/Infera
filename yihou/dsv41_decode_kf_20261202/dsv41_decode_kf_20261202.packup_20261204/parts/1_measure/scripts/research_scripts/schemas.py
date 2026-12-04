import json, sys, pathlib, statistics
root = pathlib.Path(sys.argv[1])
filt = sys.argv[2:] 
for f in sorted(root.glob('aklr/plugins/**/impls/**/*.json')):
    rel = str(f.relative_to(root))
    if filt and not any(x in rel for x in filt): continue
    try: d = json.load(open(f))
    except Exception as e: print('ERR', rel, e); continue
    if 'workloads' not in d: continue
    k = d.get('kernel', {})
    tg = ','.join(t.get('arch','?') for t in k.get('targets', []))
    ws = d['workloads']
    sp = [w['speedup'] for w in ws if w.get('speedup')]
    acc = {}
    for w in ws: acc[w.get('accuracy')] = acc.get(w.get('accuracy'),0)+1
    consts = {a:v.get('value') for a,v in d.get('axes',{}).items() if v.get('type')=='const'}
    vars_ = [a for a,v in d.get('axes',{}).items() if v.get('type')=='var']
    rng = {}
    for a in vars_:
        vals = sorted({w['axes'].get(a) for w in ws if a in w['axes']})
        rng[a] = (vals[0], vals[-1], len(vals)) if vals else None
    s = f"min{min(sp):.2f}/med{statistics.median(sp):.2f}/max{max(sp):.2f}" if sp else "unmeasured"
    print(f"{d['contract_id']} | {d['name']} | {k.get('language')} | {tg} | n={len(ws)} acc={acc} | sp {s} | const={consts} | var={rng} | auth={k.get('author','')} | {rel}")
