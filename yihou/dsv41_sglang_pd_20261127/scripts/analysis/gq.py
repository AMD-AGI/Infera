import sys, collections
for path in sys.argv[1:]:
    s = collections.defaultdict(list)
    for line in open(path):
        p = line.split()
        if len(p) < 4: continue
        port, name = p[1], p[2].split("{")[0]
        if name in ("sglang:num_queue_reqs", "sglang:num_running_reqs", "sglang:num_prefill_inflight_queue_reqs", "sglang:num_decode_prealloc_queue_reqs", "sglang:num_decode_transfer_queue_reqs"):
            try: s[(port, name)].append(float(p[3]))
            except ValueError: pass
    print("==", path.split("/")[-2])
    for k in sorted(s): v = s[k]; v2 = v[len(v)//3:]; print(f"  {k[0]} {k[1]:45s} mean(last 2/3)={sum(v2)/max(len(v2),1):8.1f} n={len(v2)}")
