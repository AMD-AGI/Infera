"""kfov_hits_summary.py <kfov dir>: per process (kfov_state_<pid>.json, the ab_overlay5q periodic state dump), the patched
modules and hit counters aggregated by family: overlay kernel hits (topk, moe_R*, smla_n*/smla_gen_n*, mhc_*, gemm, idx_*)
vs fallbacks to the original kernel (*_orig_*). Written at packup; report-only."""
import json, glob, os, sys, re, collections
D = sys.argv[1]
print("| pid | ppid | done | patched modules | overlay hits by family | orig (fallback) hits by family |")
print("|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(D, "kfov_state_*.json")), key=lambda p: int(re.findall(r"(\d+)", os.path.basename(p))[0])):
    d = json.load(open(f))
    ov, orig = collections.Counter(), collections.Counter()
    for k, v in d.get("hits", {}).items():
        if "_orig" in k:
            orig[k.split("_orig")[0] + "_orig_" + re.sub(r"_n\d+$|\d+$", "", k.split("_orig_")[1])] += v
        else:
            fam = re.sub(r"_?(R|n)\d+$", "", k)
            ov[fam] += v
    if not d.get("hits") and not d.get("done"):
        continue
    print(f"| {d['pid']} | {d['ppid']} | {d['done']} | {len(d.get('patched', []))} | "
          + ", ".join(f"{k}={v}" for k, v in sorted(ov.items())) + " | " + ", ".join(f"{k}={v}" for k, v in sorted(orig.items())) + " |")
