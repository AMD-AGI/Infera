# usage: python3 -I sme_gauges.py <server_metrics_export.csv> <metric-regex>
# per (endpoint, metric, window/label) aggregate over dp ranks: avg of avg, min/max over ranks, avg of p50/p90.
import csv,re,sys,collections
p,rx=sys.argv[1],re.compile(sys.argv[2])
hdr=None; agg=collections.defaultdict(list)
for row in csv.reader(l for l in open(p) if not l.startswith('#')):
    if row and row[0]=='Endpoint': hdr=row; continue
    if not hdr or len(row)<5: continue
    d=dict(zip(hdr,row))
    if d.get('Type')=='gauge' and rx.search(d.get('Metric','')):
        key=(d['Endpoint'].split(':')[-1], d['Metric'], d.get('window','') or d.get('stage','') or d.get('reason',''))
        agg[key].append(d)
for k in sorted(agg):
    v=agg[k]; f=lambda c:[float(x[c]) for x in v if x.get(c) not in (None,'')]
    m=lambda c:(sum(f(c))/len(f(c))) if f(c) else float('nan')
    print(k[0],k[1],k[2],'n=%d'%len(v),'avg=%.4g'%m('avg'),'p50=%.4g'%m('p50'),'p90=%.4g'%m('p90'),'min=%.4g'%min(f('min')),'max=%.4g'%max(f('max')), 'per-rank-avg=['+','.join('%.4g'%x for x in f('avg'))+']')
