import pickle,collections,bisect
T0=5180511592176.014
def rel(t): return (t-T0)/1e6
E={}
for r in (0,1):
    ev=pickle.load(open(f'/var/tmp/yihou/ev{r}.pkl','rb'))
    E[r]=ev
g={r:sorted([e for e in E[r] if e.get('cat') in('kernel','gpu_memcpy')],key=lambda e:e['ts']) for r in (0,1)}
nc={r:[e for e in g[r] if e['name'].startswith('ncclDev')] for r in (0,1)}
# print sample event args
print(nc[1][0])
rt1=[e for e in E[1] if e.get('cat')=='cuda_runtime']
print([e for e in rt1 if e['name']=='hipLaunchKernel'][0])
# pairing DP0 vs DP1 nccl i
print('i  dp0_start dp0_end  dp1_start dp1_end  d_start(1-0) d_end(1-0) ms')
for i in list(range(0,10))+list(range(80,86))+list(range(158,164)):
    a=nc[0][i];b=nc[1][i]
    print(i,'%.6f %.6f  %.6f %.6f  %.3f %.3f'%(rel(a['ts']),rel(a['ts']+a['dur']),rel(b['ts']),rel(b['ts']+b['dur']),(b['ts']-a['ts'])/1e3,(b['ts']+b['dur']-a['ts']-a['dur'])/1e3))
import statistics
ds=[(nc[1][i]['ts']+nc[1][i]['dur']-nc[0][i]['ts']-nc[0][i]['dur'])/1e3 for i in range(164)]
print('end diff ms med %.3f min %.3f max %.3f'%(statistics.median(ds),min(ds),max(ds)))
ds=[(nc[1][i]['ts']-nc[0][i]['ts'])/1e3 for i in range(164)]
print('start diff ms med %.3f min %.3f max %.3f'%(statistics.median(ds),min(ds),max(ds)))
