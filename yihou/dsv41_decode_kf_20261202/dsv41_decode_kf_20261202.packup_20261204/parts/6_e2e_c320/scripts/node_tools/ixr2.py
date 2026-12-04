import json, sys
R = "/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs"
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, p + k + ".")
        else: yield p + k, v
for t in sys.argv[1:]:
    d = json.load(open(f"{R}/s16-{t}-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json"))
    f = dict(flat(d))
    keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items() if any(s in k.lower() for s in
            ("tput_per_gpu", "throughput_per_gpu", "tpot", "intvty", "interactiv", "num_requests", "error"))
            and not any(s in k for s in ("p1.", "p99", "p25", "p75", "p10", "std", "min", "max"))}
    print(t, json.dumps(keep)[:1400])
