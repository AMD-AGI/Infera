# Per-rank, per-step routed-MoE kernel time (mfma_moe1/moe2) and attention (opus_mla) time, to compare EP4 load skew across ranks.
import gzip, json, sys, re
pat = {"moe": re.compile(r"mfma_moe[12]|gemm[12]_a4w4"), "mla": re.compile(r"opus_mla|sparse_mla"), "nccl": re.compile(r"ncclDevKernel")}
for path in sys.argv[2:]:
    ev = json.load(gzip.open(path))["traceEvents"]
    steps = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith(sys.argv[1])], key=lambda e: e["ts"])
    ks = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
    out = []
    for i in (2, 3, 4, 5):
        s = steps[i]; t0, t1 = s["ts"], s["ts"] + s["dur"]
        r = {k: 0.0 for k in pat}
        for e in ks:
            if t0 <= e["ts"] < t1:
                for k, p in pat.items():
                    if p.search(e["name"]): r[k] += e["dur"] / 1000
        out.append(" ".join(f"{k}={v:.1f}" for k, v in r.items()))
    print(path.split("/")[-1][:40], " | ".join(out))
