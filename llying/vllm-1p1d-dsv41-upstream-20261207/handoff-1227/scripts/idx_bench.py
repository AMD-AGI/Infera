"""idx_bench.py (12-25): times the aiter kernels of DeepSeek-V4.1's dense index layers on a decode step past 768 rows,
as vLLM's rocm_paged_mxfp4_indexer._dense_decode calls them (32 heads, D 128, block size 128, 3 rows a request).
Layers 2, 8, 14: compress ratio 2, top-512. Layer 20 (candidate source): ratio 1, block scores of 8 columns, their
top-2048, then top-512. Same inputs (seeds) in every image; prints one JSON line per case with the median us per call.
  python3 idx_bench.py [CASE ...]     CASE = N x spec, dsweep_client.py's length specs"""
import json, random, statistics, sys, time
import torch
from aiter.ops.topk import top_k_per_row_decode
from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa
H, D, NEXT_N, BLOCK, MAXLEN = 32, 128, 3, 128, 1 << 20
dev = torch.device("cuda"); ZERO_K = __import__("os").environ.get("ZERO_K") == "1"  # index keys all zero, as dsweep filled them

def k(s): return int(float(s[:-1]) * 1000) if s.endswith("k") else int(s)
def lengths(spec, n):  # as scripts/dsweep_client.py
    if "+1x" in spec:
        short, long = spec.split("+1x"); return [k(long)] + [k(short)] * (n - 1)
    if not spec.startswith("mix"): return [k(spec)] * n
    mean, r = k(spec[3:]), random.Random(11)
    raw = [r.lognormvariate(0.0, 1.0) for _ in range(n)]
    scale = mean / (sum(raw) / n)
    for _ in range(20):
        ls = [min(850_000, max(2_000, int(x * scale))) for x in raw]
        scale *= mean / (sum(ls) / n)
    return ls

def timed(fn, n=25, warm=6):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e6)
    return round(statistics.median(ts), 1)

def topk(logits, lens, k_):
    out = torch.empty((logits.shape[0], k_), dtype=torch.int32, device=dev)
    def f(): top_k_per_row_decode(logits, 1, lens, out, logits.shape[0], logits.stride(0), logits.stride(1), k=k_)
    return f, out

def layer(ls, ratio, blocks):
    torch.manual_seed(1); g = torch.Generator(device=dev).manual_seed(1)
    page, width, B = BLOCK // ratio, MAXLEN // ratio, len(ls)
    ctx = torch.tensor([x // ratio for x in ls], dtype=torch.int32, device=dev)
    per = [(x // ratio + page - 1) // page for x in ls]
    ids = torch.randperm(sum(per), generator=g, device=dev).to(torch.int32)
    table = torch.zeros((B, MAXLEN // BLOCK), dtype=torch.int32, device=dev)
    o = 0
    for i, p in enumerate(per): table[i, :p] = ids[o:o + p]; o += p
    kv = torch.randint(0, 256, (sum(per), page, 1, D // 2 + D // 32), dtype=torch.uint8, device=dev)
    kv[..., D // 2:] = torch.randint(120, 135, (sum(per), page, 1, D // 32), dtype=torch.uint8, device=dev)
    if ZERO_K: kv.zero_()
    q = torch.randint(0, 256, (B, NEXT_N, H, D // 2), dtype=torch.uint8, device=dev)
    qs = torch.randint(120, 135, (B, NEXT_N, H, D // 32), dtype=torch.uint8, device=dev)
    w = torch.randn(B * NEXT_N, H, dtype=torch.float32, device=dev)
    seq = torch.tensor(ls, dtype=torch.int32, device=dev)
    rows = ((seq[:, None] - NEXT_N + 1 + torch.arange(NEXT_N, device=dev)) // ratio).to(torch.int32).reshape(-1)
    words = max(4 * pa.SCHED_SLOT_CAP, 4 * pa.select_config(H, D, NEXT_N, page)["target_wgs"])
    buf = torch.empty(words, dtype=torch.int32, device=dev)
    sched = lambda: pa.build_schedule(ctx, NEXT_N, H, D, page, out=buf, row_ends=rows, max_model_len=width)
    s = sched()
    logits = torch.empty((B * NEXT_N, width), dtype=torch.float32, device=dev)
    kw = {}
    if blocks:
        scores = torch.empty((B * NEXT_N, width // 8), dtype=torch.float32, device=dev)
        kw = dict(calc_block_scores=True, block_scores=scores, candidate_block_size=8)
    score = lambda: pa.paged_mxfp4_mqa_logits(q, qs, kv, w, ctx, table, width, out_logits=logits, clean_logits=False, row_ends=rows, schedule=s, **kw)
    r = {"schedule_slots": None if s is None else s.numel() // 4}
    if s is not None: r["schedule"] = timed(sched)
    r["logits"] = timed(score)
    f, out = topk(logits, rows, 512); r["topk512"] = timed(f); r["sum512"] = int(out.sort(1)[0].to(torch.int64).sum())
    if blocks:
        f, out = topk(scores, (rows + 7) // 8, 2048); r["topk2048_blocks"] = timed(f)
    return r

cases = sys.argv[1:] or ["330x90k", "330x90k+1x850k", "330x150k", "330xmix100k", "330xmix150k", "250xmix150k"]
import importlib.metadata as m
print(json.dumps({"versions": {p: m.version(p) for p in ("amd-aiter", "flydsl", "torch")}, "gpu": torch.cuda.get_device_name(0)}), flush=True)
for c in cases:
    n, spec = c.split("x", 1); ls = lengths(spec, int(n))
    a = layer(ls, 2, False); torch.cuda.empty_cache(); b = layer(ls, 1, True); torch.cuda.empty_cache()
    step = 3 * sum(a.get(x, 0) for x in ("logits", "topk512")) + sum(b.get(x, 0) for x in ("logits", "topk512", "topk2048_blocks"))
    print(json.dumps({"case": c, "rows": 3 * len(ls), "ratio2": a, "ratio1": b, "step_us": round(step)}), flush=True)
