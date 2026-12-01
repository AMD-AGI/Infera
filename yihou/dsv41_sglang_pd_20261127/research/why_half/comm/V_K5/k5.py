#!/usr/bin/env python3
# Independent re-derivation of K5 (verifier). Usage: k5.py <trace.gz> ...
import gzip, json, re, sys, bisect, collections
B = [
 ("comm", r"nccl|rccl|all_?gather|reduce_?scatter|cross_device_reduce|all_?reduce|quick_?reduce|custom_ar|mori|deepep"),
 ("moe", r"mfma_moe|a4w4_port|gemm[12]_a4w4|fused_moe|moe_sort|MoeSorting|moe_align|topk_?gating|topkGating|topk_softmax|grouped_topk"),
 ("indexer", r"mqa_logits|radix_topk|topk_main_kernel|topKPerRow|topk_transform|prefill_topk|index_q|indexer|fp4_index"),
 ("mhc", r"mhc|hc_|sinkhorn"),
 ("engram", r"engram"),
 ("smla", r"sparse_mla|opus_mla|mla_v4|c2_decode|_attn|attention"),
 ("rope", r"rope|FullCache|kv_cache|k_cache|KVLayout|kv_blocks|swa_|compress|flash_?mla"),
 ("dense", r"flydsl|bmm|gemm|Cijk|hgemm|matmul|wvSplitK|wv_splitk"),
 ("norm", r"rmsnorm|layernorm|silu|gelu|act_and_mul"),
 ("quant", r"quant|scale_layout|mxfp8|mxfp4"),
]
CB=[(k,re.compile(p,re.I)) for k,p in B]
def bk(n):
    for k,p in CB:
        if p.search(n): return k
    return "rest"
for f in sys.argv[1:]:
    ev=json.load(gzip.open(f))["traceEvents"]
    steps=sorted([e for e in ev if e.get("cat")=="user_annotation" and re.match(r"step\[|execute_context_",e["name"])],key=lambda e:e["ts"])
    rt={e["args"]["correlation"]:e for e in ev if e.get("cat")=="cuda_runtime" and "correlation" in e.get("args",{})}
    st=[s["ts"] for s in steps]
    per=collections.defaultdict(list)
    for k in ev:
        if k.get("cat")!="kernel": continue
        r=rt.get(k["args"].get("correlation"))
        if not r: continue
        i=bisect.bisect_right(st,r["ts"])-1
        if i>=0 and r["ts"]<=steps[i]["ts"]+steps[i]["dur"]: per[i].append(k)
    print("##",f.split("/")[-1][:60])
    for i,s in enumerate(steps):
        ks=per.get(i,[])
        if not ks: continue
        a=collections.Counter()
        for k in ks: a[bk(k["name"])]+=k["dur"]/1e3
        tot=sum(a.values()); t0=min(k["ts"] for k in ks); t1=max(k["ts"]+k["dur"] for k in ks)
        print(f"{i:2d} {s['name'][:34]:34s} t0={t0/1e3:.0f} span={(t1-t0)/1e3:6.1f} ksum={tot:6.1f} "+" ".join(f"{k}={a[k]:.1f}" for k,_ in B+[('rest',0)]))
