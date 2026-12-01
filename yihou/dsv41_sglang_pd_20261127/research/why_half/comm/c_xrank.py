import gzip, json, sys, glob
# per-call cross-rank min/max of ncclDevKernel durations (steps 2-6, 82 calls/step)
fs = sorted(glob.glob(sys.argv[1] + '/*TP-*.trace.json.gz'))
D = []
for f in fs:
    d = json.load(gzip.open(f))
    k = sorted([e for e in d['traceEvents'] if e.get('ph') == 'X' and 'ncclDevKernel' in str(e.get('name', ''))], key=lambda e: e['ts'])
    D.append([e['dur'] / 1000 for e in k])
n = min(len(x) for x in D)
print('ranks', len(D), 'calls', [len(x) for x in D])
mins = [0.0] * 82; maxs = [0.0] * 82; cnt = 0
for s in range(2, 7):
    for c in range(82):
        v = [x[s * 82 + c] for x in D]
        mins[c] += min(v); maxs[c] += max(v)
    cnt += 1
tot_min = sum(mins) / cnt; tot_max = sum(maxs) / cnt
print('per-step sum of per-call min over ranks %.1f ms, max %.1f ms' % (tot_min, tot_max))
big = range(1, 41)
print('big calls (L0-19 AG/RS): sum min %.1f, sum max %.1f' % (sum(mins[c] for c in big) / cnt, sum(maxs[c] for c in big) / cnt))
for c in range(0, 43):
    L = (c - 1) // 2 if 1 <= c <= 40 else None
    op = ('AG' if (c - 1) % 2 == 0 else 'RS') if L is not None else '-'
    print(c, L, op, 'min %.2f max %.2f' % (mins[c] / cnt, maxs[c] / cnt))
