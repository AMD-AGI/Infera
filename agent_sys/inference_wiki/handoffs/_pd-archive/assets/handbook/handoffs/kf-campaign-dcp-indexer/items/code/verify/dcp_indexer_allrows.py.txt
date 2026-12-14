"""DCP split indexer: pristine pipeline vs KF candidate per verify row count (6 x bs_graph), on the driver's
SYNTHETIC inputs. Copy of the sweep that produced the all-rows table in items/result/kernel_level.csv.
Run next to ../task/driver.py (which imports dcp_indexer_kernel = the pristine file) and graph_harness.py, with the
candidate saved as kf_cand.py. Note: it says nothing about real inputs (see dcp_indexer_realdata.py) - this sweep
was "never slower, always exact" and the kernel still regressed end to end."""
import importlib.util, statistics
import torch
import driver as D
from graph_harness import cuda_graph_bench
spec = importlib.util.spec_from_file_location("kfc", "kf_cand.py"); kfc = importlib.util.module_from_spec(spec); spec.loader.exec_module(kfc)
pools = D.make_pools(D.N_LAYERS, "cuda")
for bs in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96):
    c, ref = D.make_case(bs, 0, pools[0], "cuda")
    res, ok = {}, True
    for name, fn in (("prod", D.dcp_indexer_topk), ("kf", kfc.dcp_indexer_topk)):
        def one(pool, fn=fn):
            kv = pool.view(D.NUM_PAGES, D.PS, 1, D.D + 4)
            return fn(c["q"], kv, c["w"], c["tab0"], c["len0"], c["real_pt"], c["other"], D.TOPK)
        out = one(pools[0])
        s, same, rec = D.recall_db(out, ref)
        ok &= same == ref.shape[0]
        r = cuda_graph_bench(lambda: [one(p) for p in pools], warmup=10, iters=30)
        res[name] = statistics.median(t / len(pools) for t in r["times_ms"])
    print(f"rows {6 * bs:4d}: prod {res['prod']:.4f} ms  kf {res['kf']:.4f} ms  x{res['prod'] / res['kf']:.2f}  exact={ok}", flush=True)
