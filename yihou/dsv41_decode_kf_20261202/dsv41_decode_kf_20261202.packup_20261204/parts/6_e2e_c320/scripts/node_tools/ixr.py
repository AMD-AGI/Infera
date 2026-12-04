import json, sys
R = "/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs"
for t in sys.argv[1:]:
    d = json.load(open(f"{R}/s16-{t}-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json"))
    keys = [k for k in d if any(s in k.lower() for s in ("per_gpu", "tpot", "itl", "intvty", "interactiv", "error", "request_throughput", "accept"))]
    print(t, {k: (round(d[k], 3) if isinstance(d[k], float) else d[k]) for k in keys})
