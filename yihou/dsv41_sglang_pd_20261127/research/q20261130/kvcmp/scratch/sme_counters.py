# usage: python3 -I sme_counters.py <server_metrics_export.csv> <metric-regex>
# prints counter 'total' (delta over the aiperf profiling window) per endpoint/metric/labels, plus the sum over dp ranks.
import csv,re,sys,collections
p,rx=sys.argv[1],re.compile(sys.argv[2])
hdr=None; tot=collections.defaultdict(float); n=collections.Counter()
LBL=('cache_source','mode','pool','reason','kind','category','cache_type','outcome','source','stage','role','engine')
for row in csv.reader(l for l in open(p) if not l.startswith('#')):
    if row and row[0]=='Endpoint': hdr=row; continue
    if not hdr or len(row)<5: continue
    d=dict(zip(hdr,row))
    if d.get('Type')=='counter' and rx.search(d.get('Metric','')):
        lab=','.join('%s=%s'%(k,d[k]) for k in LBL if d.get(k))
        key=(d['Endpoint'].split(':')[-1],d['Metric'],lab)
        tot[key]+=float(d['total']); n[key]+=1
for k in sorted(tot): print(k[0],k[1],k[2],'n_series=%d'%n[k],'sum_total=%.6g'%tot[k])
