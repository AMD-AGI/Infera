#!/usr/bin/env python3
"""ONE shared kernel-name bucket regex set applied to both engines' P traces.
Usage: buckets.py vllm <r0.gz> <r1.gz>      (full steps: CPU annotation execute_context_N(T), T>=16000)
       buckets.py sglang <TP-*.gz ...> --steps 2,3,4,5,6   (step[EXTEND ...] annotations)
Kernels are attributed to a step by their launching runtime call lying inside the step's CPU annotation range."""
import sys, re, collections
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load import load, enclosing, assign_steps, busy_union
# order matters: first match wins
B = [
 ("comm",        r"nccl|rccl|all_?gather|reduce_?scatter|cross_device_reduce|all_?reduce|quick_?reduce|custom_ar|mori|deepep"),
 ("moe_routed",  r"mfma_moe|a4w4_port|gemm[12]_a4w4|fused_moe|moe_sort|MoeSorting|moe_align|topk_?gating|topkGating|topk_softmax|grouped_topk"),
 ("indexer",     r"mqa_logits|radix_topk|topk_main_kernel|topKPerRow|topk_transform|prefill_topk|index_q|indexer|fp4_index"),
 ("mhc",         r"mhc|hc_|sinkhorn"),
 ("engram",      r"engram"),
 ("sparse_mla",  r"sparse_mla|opus_mla|mla_v4|c2_decode|_attn|attention"),
 ("rope_kv_aux", r"rope|FullCache|kv_cache|k_cache|KVLayout|kv_blocks|swa_|compress|flash_?mla"),
 ("dense_gemm",  r"flydsl|bmm|gemm|Cijk|hgemm|matmul|wvSplitK|wv_splitk"),
 ("norm_act",    r"rmsnorm|layernorm|silu|gelu|act_and_mul"),
 ("quant",       r"quant|scale_layout|mxfp8|mxfp4"),
 ("elem_copy",   r"elementwise|Memcpy|Memset|memcpy|copy|fill|index|gather|scatter|arange|reduce_kernel|rocprim|copyBuffer|Functor"),
]
CB = [(k, re.compile(p, re.I)) for k, p in B]
def bucket(n):
    for k, p in CB:
        if p.search(n): return k
    return "other"
KEYS = [k for k, _ in B] + ["other"]

def run(files, step_re, select):
    allrows = []; unb = collections.Counter(); unb_op = {}; members = collections.defaultdict(collections.Counter)
    for fi, f in enumerate(files):
        d, ev, rt, ops, starts, kern, ua = load(f, step_re)
        st = assign_steps(kern, rt, ua)
        for i, u in enumerate(ua):
            if not select(fi, i, u): continue
            ks = st.get(i, [])
            if not ks: continue
            agg = collections.Counter()
            for k in ks:
                b = bucket(k["name"]); agg[b] += k["dur"]; members[b][k["name"][:80]] += k["dur"]
                if b == "other":
                    nm = k["name"][:90]; unb[nm] += k["dur"]
                    if nm not in unb_op:
                        r = rt.get(k["args"].get("correlation"))
                        e = [x for x in enclosing(ops, starts, r["tid"], r["ts"]) if not re.match(step_re, x)] if r else []
                        unb_op[nm] = (" > ".join(e[-2:]) if e else (r["name"] if r else "?"))[:70]
            g0 = min(k["ts"] for k in ks); g1 = max(k["ts"] + k["dur"] for k in ks)
            allrows.append((fi, i, u["name"][:44], (g1 - g0) / 1e3, busy_union(ks) / 1e3, sum(agg.values()) / 1e3, {k: agg[k] / 1e3 for k in KEYS}))
    return allrows, unb, unb_op, members

def show(tag, rows, unb, unb_op, members, nsteps):
    print(f"\n##### {tag}: {len(rows)} rank-steps")
    hdr = f"{'rk':>2} {'st':>2} {'span':>6} {'busy':>6} {'ksum':>6} " + " ".join(f"{k[:9]:>9}" for k in KEYS)
    print(hdr)
    for (fi, i, nm, sp, bu, ksum, a) in rows:
        print(f"{fi:2d} {i:2d} {sp:6.1f} {bu:6.1f} {ksum:6.1f} " + " ".join(f"{a[k]:9.1f}" for k in KEYS))
    n = len(rows)
    mean = {k: sum(r[6][k] for r in rows) / n for k in KEYS}
    print(f"MEAN  {sum(r[3] for r in rows)/n:6.1f} {sum(r[4] for r in rows)/n:6.1f} {sum(r[5] for r in rows)/n:6.1f} " + " ".join(f"{mean[k]:9.1f}" for k in KEYS))
    print(f"top unbucketed ('other') names, ms per rank-step, with launching cpu op:")
    for nm, v in unb.most_common(15): print(f"   {v/1e3/n:7.2f}  {nm}   [op: {unb_op.get(nm,'')}]")
    print("bucket members (top 6 per bucket, ms per rank-step):")
    for k in KEYS:
        print(f"  [{k}] " + " | ".join(f"{v/1e3/n:.2f} {m[:60]}" for m, v in members[k].most_common(6)))
    return mean

if __name__ == "__main__":
    eng = sys.argv[1]
    if eng == "vllm":
        files = sys.argv[2:4]
        def sel(fi, i, u):
            m = re.match(r"execute_context_\d+\((\d+)\)", u["name"]); return m and int(m.group(1)) >= 16000
        rows, unb, uo, mem = run(files, r"execute_context_", sel)
        show("vLLM P (DP2, MoE-TP2 AgRs) full 16k rank-steps", rows, unb, uo, mem, len(rows))
    else:
        args = sys.argv[2:]; steps = [2, 3, 4, 5, 6]
        if "--steps" in args:
            j = args.index("--steps"); steps = [int(x) for x in args[j + 1].split(",")]; args = args[:j] + args[j + 2:]
        # steady steps are chosen by time on rank 0 (rank 3's profile window starts one step earlier: index +1)
        import gzip, json
        t0s = []
        def sel_factory():
            ref = {}
            def sel(fi, i, u):
                return (fi, i) in ref
            return sel, ref
        sel, ref = sel_factory()
        firsts = []
        for fi, f in enumerate(args):
            d, ev, rt, ops, starts, kern, ua = load(f, r"step\[")
            firsts.append([u["ts"] for u in ua])
        for s in steps:
            t = firsts[0][s]
            for fi in range(len(args)):
                i = min(range(len(firsts[fi])), key=lambda x: abs(firsts[fi][x] - t)); ref[(fi, i)] = 1
        rows, unb, uo, mem = run(args, r"step\[", sel)
        show("SGLang P (TP4 DPA4 EP4) steady 16k rank-steps", rows, unb, uo, mem, len(rows))
