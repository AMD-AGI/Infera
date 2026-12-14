#!/usr/bin/env python3
"""Per-schema aklr-validate speedups from an AKLR_MEASURED_DIR tree. Usage: speedup_table.py <measured_dir>"""
import collections, glob, json, os, sys
root = sys.argv[1]
res = collections.defaultdict(list)
for f in glob.glob(os.path.join(root, '**/*.json'), recursive=True):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    ws = d.get('workloads') or []
    sp = [w.get('speedup') or (w.get('measurement') or {}).get('speedup') for w in ws]
    sp = [s for s in sp if isinstance(s, (int, float))]
    op = f.split('/impls/')[0].split('/')[-1]
    res[op].append((os.path.basename(os.path.dirname(f)), len(ws), len(sp), min(sp) if sp else None, max(sp) if sp else None, sum(s >= 1.05 for s in sp)))
print('| op | schema | workloads | measured | min | max | >=1.05 |\n|---|---|---|---|---|---|---|')
for op, v in sorted(res.items()):
    for r in v:
        print('| ' + ' | '.join(str(x) for x in (op, *r)) + ' |')
