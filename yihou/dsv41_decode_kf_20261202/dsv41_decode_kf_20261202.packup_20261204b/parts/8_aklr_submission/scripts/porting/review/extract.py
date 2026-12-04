import json,sys,os
src,out=sys.argv[1],sys.argv[2]
d=json.load(open(src)); k=d["kernel"]
os.makedirs(out,exist_ok=True)
for s in k["sources"]:
    open(os.path.join(out,s["path"]),"w").write(s["content"])
print(src.split("/")[-2], k["language"], k["entry_point"], k.get("requires"), [s["path"] for s in k["sources"]], "workloads", len(d.get("workloads",[])))
