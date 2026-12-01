import gzip, json, sys
f = sys.argv[1]
d = json.load(gzip.open(f))
ev = [e for e in d['traceEvents'] if e.get('ph') == 'X']
steps = sorted([e for e in ev if str(e.get('name','')).startswith('step[')], key=lambda e: e['ts'])
nccl = sorted([e for e in ev if 'ncclDevKernel' in str(e.get('name',''))], key=lambda e: e['ts'])
# GPU kernels are on GPU timeline; map by correlation to cpu launches is unavailable here -> use ts window of step (cpu) shifted? use gpu ts order
print('steps', len(steps), 'nccl', len(nccl))
# split nccl into steps by large gaps: group per step by count 82
for si in range(0, min(len(nccl), 82*8), 82):
    grp = nccl[si:si+82]
    durs = [round(e['dur']/1000, 2) for e in grp]
    print(si//82, round(sum(durs),1), durs)
