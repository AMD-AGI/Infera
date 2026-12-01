import gzip, json, sys, collections
d = json.load(gzip.open(sys.argv[1]))
ev = [e for e in d['traceEvents'] if e.get('ph') == 'X']
names = collections.Counter()
for e in ev:
    n = str(e.get('name',''))
    if 'nccl' in n.lower() or 'allreduce' in n.lower() or 'all_gather' in n.lower() or 'reduce_scatter' in n.lower() or 'cross_device' in n.lower():
        names[(n[:90], e.get('cat'))] += 1
for k, v in names.most_common(30): print(v, k)
k = sorted([e for e in ev if 'ncclDevKernel' in str(e.get('name',''))], key=lambda e: e['ts'])
print('n', len(k))
# print first 200 durations with gaps marker
prev = None; line = []
for e in k[:400]:
    if prev is not None and e['ts'] - prev > 20000: print(len(line), round(sum(line),1), line); line = []
    line.append(round(e['dur']/1000, 2)); prev = e['ts'] + e['dur']
print(len(line), round(sum(line),1), line)
