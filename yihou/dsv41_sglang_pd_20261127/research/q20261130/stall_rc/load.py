import gzip,json,sys,pickle,collections
D='/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/results/prof_slow2_v3228r31/'
F={0:D+'slow2-1796037518.5247502-TP-0-DP-0.trace.json.gz',1:D+'slow2-1796037518.5247502-TP-1-DP-1.trace.json.gz'}
for r,f in F.items():
    j=json.load(gzip.open(f))
    ev=j['traceEvents']
    print(r,len(ev),{k:v for k,v in j.items() if k!='traceEvents' and not isinstance(v,(list,dict))})
    print(' baseTimeNanoseconds',j.get('baseTimeNanoseconds'), 'deviceProperties' in j)
    c=collections.Counter((e.get('ph'),e.get('cat')) for e in ev)
    print(c.most_common(30))
    pickle.dump(ev,open(f'/var/tmp/yihou/ev{r}.pkl','wb'))
