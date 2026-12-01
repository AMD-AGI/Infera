import gzip,json,sys,glob,re,collections
fs=sorted(glob.glob('/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/research/why_half/traces_v3190/*TP-*.trace.json.gz'))
allnames=collections.Counter()
for f in fs:
    d=json.load(gzip.open(f)); ev=d['traceEvents']
    steps=sorted([e for e in ev if e.get('ph')=='X' and str(e.get('name','')).startswith('step[EXTEND')],key=lambda e:e['ts'])
    gpu=[e for e in ev if e.get('ph')=='X' and e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    # gpu steps: use user annotation on gpu side if exists
    gsteps=sorted([e for e in ev if e.get('ph')=='X' and e.get('cat')=='gpu_user_annotation' and str(e.get('name','')).startswith('step[')],key=lambda e:e['ts'])
    for e in gpu:
        n=e['name']
        if re.search(r'nccl|rccl|allreduce|all_reduce|AllReduce|quick|cross_device|custom_ar|all_gather|reduce_scatter|mori|a2a|dispatch|combine',n,re.I): allnames[n[:80]]+=1
    print(f.split('/')[-1][:45],'cpu steps',len(steps),'gpu steps',len(gsteps))
    use=gsteps if gsteps else steps
    res=[]
    for s in use:
        t0,t1=s['ts'],s['ts']+s['dur']
        c=[e for e in gpu if 'ncclDevKernel' in e['name'] and t0<=e['ts']<t1]
        names=collections.Counter(e['name'] for e in c)
        big=sorted([e['dur'] for e in c],reverse=True)
        res.append((len(c),round(sum(e['dur'] for e in c)/1e3,1),round(s['dur']/1e3),dict(names), round(sum(big[:40])/1e3,1)))
    for r in res: print('  ',r)
print(allnames)
