import json, sys, pathlib, statistics, re, collections
root = pathlib.Path(sys.argv[1]); pat = re.compile(sys.argv[2])
g = collections.OrderedDict()
for f in sorted(root.glob('aklr/plugins/**/impls/**/*.json')):
    d = json.load(open(f))
    if 'workloads' not in d or not pat.search(d['contract_id']): continue
    key = (d['contract_id'], d['name'])
    e = g.setdefault(key, dict(files=0, lang=set(), tg=set(), sp=[], n=0, unm=0, fail=0, vars=collections.defaultdict(set), consts=None, dir=str(f.parent.parent.parent.relative_to(root)), auth=set()))
    k = d['kernel']; e['files'] += 1; e['lang'].add(k['language']); e['tg'] |= {t.get('arch') for t in k['targets']}
    if k.get('author'): e['auth'].add(k['author'])
    for w in d['workloads']:
        e['n'] += 1
        if w.get('speedup'): e['sp'].append(w['speedup'])
        if w.get('accuracy') is None: e['unm'] += 1
        if w.get('accuracy') == 'failed': e['fail'] += 1
        for a,v in w['axes'].items(): e['vars'][a].add(v)
for (cid,name),e in g.items():
    sp = e['sp']; s = f"{min(sp):.2f}/{statistics.median(sp):.2f}/{max(sp):.2f}" if sp else "-"
    ge = sum(1 for x in sp if x>=1.05)
    v = ' '.join(f"{a}[{min(x)}..{max(x)}#{len(x)}]" for a,x in e['vars'].items())
    print(f"{name} | {','.join(e['lang'])} | {','.join(sorted(e['tg']))} | files={e['files']} wl={e['n']} unm={e['unm']} fail={e['fail']} >=1.05:{ge} | sp min/med/max {s} | {v} | {e['dir']} | {','.join(e['auth'])}")
