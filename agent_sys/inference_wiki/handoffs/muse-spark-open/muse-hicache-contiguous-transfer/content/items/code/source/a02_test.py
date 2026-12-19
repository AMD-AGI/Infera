"""One-GPU re-validation of the A02 HiCache D2H coalescing candidate (staged_write_back.cuh, opt-in
SGLANG_HICACHE_ROCM_COALESCE_D2H=1) through the production entry point transfer_hicache_all_layer_staged_lf_pf
(the MHA page_first staged backup, pool_host/mha.py:557-569), on the Muse HiCache geometry:
fp8 (uint8 storage) rows of 2 KV heads x 64 = 128 B, page 16, 64-page staging chunks, two D2H pools (16 full layers ->
32 KiB pages, 46 SWA layers -> 92 KiB pages; sizes from research/profile-b00-prefill.md:43), one 405-page backup.

Which header is compiled is decided by the container mounts (pristine effective tree, or the candidate mounted over
it); this script toggles the env flag per call (the header reads getenv on every call) and records, per pool and
destination scenario: correctness vs a torch reference (written rows equal the gathered device rows of every layer,
every other host byte keeps its sentinel), sha256 of the whole host K/V buffers (compared across containers),
D2H/other memcpy counts from torch.profiler, and host submission / end-to-end times.

Destination scenarios (the real host-slot distribution is not recorded anywhere; these bracket it):
  contiguous  fresh allocator (free_slots = arange)
  churn_mixed replica of HostKVCache.alloc/free (pool_host/base.py:492-560: allocate from the head of free_slots,
              freed chunks appended in eviction order) under FIFO eviction with log-uniform 1..405-page requests
  churn_small same with 1..8-page requests
  shuffled    random page permutation (no two consecutive)
  backward    descending consecutive pages
  geo<m>      runs of geometric length (mean m pages) at scattered starts (intermediate fragmentation)
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--output", default="/agent-sys-workspace/runtime/results")
p.add_argument("--candidate", default="")
p.add_argument("--label", default="run")
p.add_argument("--flags", default="0,1")
p.add_argument("--reps", type=int, default=20)
p.add_argument("--scenarios", default="contiguous,churn_mixed,churn_small,shuffled,backward")
a = p.parse_args()
os.makedirs(a.output, exist_ok=True)

from sglang.kernels.ops.kvcache.hicache import transfer_hicache_all_layer_staged_lf_pf  # noqa: E402

PAGE, CHUNK, NPAGES, HEADS, HD = 16, 64, 405, 2, 64
HOST_PAGES, DEV_PAGES = 8192, 2048
dev = "cuda"
SENT = 0xA5


def scenario_pages(name, rng):
    if name == "contiguous":
        return np.arange(1000, 1000 + NPAGES)
    if name == "shuffled":
        return rng.permutation(HOST_PAGES)[:NPAGES]
    if name.startswith("geo"):
        # runs with geometric lengths (mean = suffix) at shuffled, non-adjacent starts on a grid of stride cap+1 (run length capped at cap = 4*mean)
        mean = int(name[3:])
        cap = 4 * mean
        starts = rng.permutation(HOST_PAGES // (cap + 1)) * (cap + 1)
        out, i = [], 0
        while len(out) < NPAGES:
            n = min(int(rng.geometric(1.0 / mean)), cap, NPAGES - len(out))
            out += list(range(starts[i], starts[i] + n))
            i += 1
        return np.asarray(out)
    if name == "backward":
        return np.arange(1000 + NPAGES - 1, 999, -1)
    hi = 405 if name == "churn_mixed" else 8
    free = np.arange(HOST_PAGES)
    release, live = [], []
    for _ in range(4000):
        need = int(np.exp(rng.uniform(0, np.log(hi + 1)))) if hi > 8 else int(rng.integers(1, hi + 1))
        while len(free) + sum(len(r) for r in release) < need:
            release.append(live.pop(0))
        if need > len(free):
            free = np.concatenate([free, *release])
            release = []
        live.append(free[:need])
        free = free[need:]
    need = NPAGES
    while len(free) + sum(len(r) for r in release) < need:
        release.append(live.pop(0))
    if need > len(free):
        free = np.concatenate([free, *release])
    return free[:need]


def runs(pages):
    r, n = [], 1
    for i in range(1, len(pages)):
        if pages[i] == pages[i - 1] + 1:
            n += 1
        else:
            r.append(n)
            n = 1
    r.append(n)
    return r


def planned_copies(pages, page_bytes, flag):
    if not flag:
        return len(pages)
    maxrun = max(1, (8 << 20) // page_bytes)
    c = 0
    for n in runs(pages):
        c += -(-n // maxrun)
    return c


def sha(t):
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


res = []
gen = torch.Generator(device=dev).manual_seed(0)
for L in (16, 46):
    dk = [torch.randint(0, 256, (DEV_PAGES * PAGE, HEADS, HD), dtype=torch.uint8, device=dev, generator=gen)
          for _ in range(L)]
    dv = [torch.randint(0, 256, (DEV_PAGES * PAGE, HEADS, HD), dtype=torch.uint8, device=dev, generator=gen)
          for _ in range(L)]
    kptr = torch.tensor([t.data_ptr() for t in dk], dtype=torch.uint64, device=dev)
    vptr = torch.tensor([t.data_ptr() for t in dv], dtype=torch.uint64, device=dev)
    hk = torch.full((HOST_PAGES * PAGE, L, HEADS, HD), SENT, dtype=torch.uint8).pin_memory()
    hv = torch.full((HOST_PAGES * PAGE, L, HEADS, HD), SENT, dtype=torch.uint8).pin_memory()
    sk = torch.empty((CHUNK * PAGE, L, HEADS, HD), dtype=torch.uint8, device=dev)
    sv = torch.empty_like(sk)
    page_bytes = PAGE * L * HEADS * HD
    rng = np.random.default_rng(1)
    src_pages = torch.randperm(DEV_PAGES, generator=torch.Generator().manual_seed(2))[:NPAGES]
    src_tok = (src_pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1).to(dev)
    ref_k = torch.stack([t[src_tok] for t in dk], 1).cpu()
    ref_v = torch.stack([t[src_tok] for t in dv], 1).cpu()
    for scen in a.scenarios.split(","):
        pages = scenario_pages(scen, rng)
        dst_tok = (torch.from_numpy(np.asarray(pages, dtype=np.int64))[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        rl = runs(list(pages))
        for flag in [f for f in a.flags.split(",") if f]:
            os.environ["SGLANG_HICACHE_ROCM_COALESCE_D2H"] = flag
            hk.fill_(SENT)
            hv.fill_(SENT)

            def call():
                transfer_hicache_all_layer_staged_lf_pf(k_ptr_src=kptr, v_ptr_src=vptr, src_indices=src_tok,
                                                        dst_indices=dst_tok, staging_k=sk, staging_v=sv,
                                                        dst_k=hk, dst_v=hv, page_size=PAGE)

            call()
            torch.cuda.synchronize()
            ok_rows = bool(torch.equal(hk[dst_tok], ref_k) and torch.equal(hv[dst_tok], ref_v))
            digest_k, digest_v = sha(hk), sha(hv)
            ck, cv = hk.clone(), hv.clone()
            ck[dst_tok] = SENT
            cv[dst_tok] = SENT
            ok_rest = bool((ck == SENT).all() and (cv == SENT).all())
            del ck, cv
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                call()
                torch.cuda.synchronize()
            names = {}
            for e in prof.events():
                if "memcpy" in e.name.lower() or "Memcpy" in e.name:
                    names[e.name] = names.get(e.name, 0) + 1
            dtoh = sum(v for k, v in names.items() if "DtoH" in k and "hipMemcpy" not in k and "cuda" not in k.lower())
            sub, e2e = [], []
            for _ in range(a.reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                call()
                t1 = time.perf_counter()
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                sub.append((t1 - t0) * 1e3)
                e2e.append((t2 - t0) * 1e3)
            rec = {"label": a.label, "layers": L, "page_bytes": page_bytes, "scenario": scen, "flag": flag,
                   "dst_runs": len(rl), "dst_run_max": max(rl), "dst_run_median": float(np.median(rl)),
                   "written_rows_equal_ref": ok_rows, "other_bytes_sentinel": ok_rest,
                   "sha256_host_k": digest_k, "sha256_host_v": digest_v,
                   "profiler_memcpy_events": names, "dtoh_device_events": dtoh,
                   "planned_copies_per_tensor": planned_copies(list(pages), page_bytes, flag == "1"),
                   "submit_ms_median": float(np.median(sub)), "e2e_ms_median": float(np.median(e2e)),
                   "submit_ms_min": float(np.min(sub)), "e2e_ms_min": float(np.min(e2e))}
            print(json.dumps(rec), flush=True)
            res.append(rec)
    del dk, dv, hk, hv, sk, sv
    torch.cuda.empty_cache()
json.dump(res, open(os.path.join(a.output, f"a02_{a.label}.json"), "w"), indent=1)
print("DONE", flush=True)
