import sys,re,collections
t=sys.argv[1]; E=int(sys.argv[2]); S=collections.defaultdict(lambda: collections.defaultdict(float))
for line in open(f'{t}/stages.txt'):
    p=line.split(' ',2)
    if len(p)<3 or p[1] not in ('6100','6300'): continue
    m=re.match(r'sglang:(prompt_tokens_total|cached_tokens_total)\{([^}]*)\} ([0-9.e+]+)',p[2])
    if not m: continue
    src=re.search(r'cache_source="(\w+)"',m.group(2)); key=m.group(1)+(':'+src.group(1) if src else '')
    S[int(p[0])][(p[1],key)]+=float(m.group(3))
ts=[x for x in sorted(S) if x<=E]; end=ts[-1]; a=[x for x in ts if x>=end-1200][0]
def tot(x,k,port=None): return sum(v for kk,v in S[x].items() if kk[1].startswith(k) and (port is None or kk[0]==port))
for port in (None,'6100','6300'):
  dp=tot(end,'prompt',port)-tot(a,'prompt',port); dc=tot(end,'cached_tokens_total',port)-tot(a,'cached_tokens_total',port); dh=tot(end,'cached_tokens_total:host',port)-tot(a,'cached_tokens_total:host',port)
  print(t,port or 'both','window %ds prompt %.0fM hit %.4f uncached %.1fM host_share %.3f'%(end-a,dp/1e6,dc/dp,(dp-dc)/1e6,dh/dc))
