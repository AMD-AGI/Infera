import sys, os
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/opt/llying/vllm-1p1d-dsv41-aus-20261129/scripts")
from p_step_breakdown import events
import pickle
tr=sys.argv[1]; out=sys.argv[2]
kern=[];ann=[];cpu=[]
for ev in events(tr):
    c=ev.get("cat")
    if c=="kernel":
        kern.append((float(ev["ts"]),float(ev["ts"])+float(ev.get("dur",0)),str(ev.get("args",{}).get("stream","")),ev["name"]))
    elif c=="gpu_user_annotation":
        ann.append((float(ev["ts"]),float(ev["ts"])+float(ev.get("dur",0)),str(ev.get("tid")),ev["name"]))
    elif c in ("user_annotation","cpu_op","python_function") :
        n=ev.get("name","")
        if c=="user_annotation" or n.startswith("execute") :
            cpu.append((float(ev["ts"]),float(ev["ts"])+float(ev.get("dur",0)),str(ev.get("tid")),n))
kern.sort();ann.sort();cpu.sort()
pickle.dump((kern,ann,cpu),open(out,"wb"))
print(len(kern),len(ann),len(cpu))
