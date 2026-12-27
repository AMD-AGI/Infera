#!/usr/bin/env python3
"""Test of instr/p_engram_prefetch.py (vllm#64500 ported to ROCm: Engram host-table rows gathered by CPU threads and
staged on the GPU ahead of the eager-prefill lookups).

One GPU, engine image (scripts/p_engram_prefetch_test.sh <name>). DSV4.1-Flash Engram dims (config.json text_config):
engram_layer_ids [1, 14], max_ngram 4 x 8 heads = 24 hash columns, head_dim 256, FP8 rows + 8 ue8m0 scale bytes
(264 B per row), 384M rows (94.4 GiB) per layer in production. Here two synthetic tables of TABLE_GIB (default 16)
GiB each in HIP VMM host memory created by the image's own helpers (engram_host_table._create_table / _map_table: the
production memory type, CPU + GPU mappings; TABLE=pinned uses pinned memory + UVA), random FP8 bytes (NaN codes
included; compared bit-wise) and scales 120..133. Hash ids uniform within each column's bucket range like the real
hash (plus dead -1 and out-of-range ids). The image's methods are the reference: ParallelEngramEmbedding.lookup
(unpatched) and Engram.prepare_embeddings / _ready_rows `_vpd_orig`. Layers are built like the image's
tests/kernels/test_engram.py (Module.__new__ + attributes) with a DP-shared HIP-VMM-like storage (huge pages, no sort),
and registered by the patched Engram._init_staging exactly as in the engine.

  A. patch + registration: wrappers installed (module blob = snapshot), both layers registered, worker started (gather
     backend, NUMA node), host staging kind.
  B. kernel (P._launch) vs the image's lookup, bit-exact, at T in TS (default 16384,5000,500 tokens -> 128- and
     16-row tiles) x {side stream (half grid), inline}: all staged; staged rows zeroed (proves the staged path is
     read: owned rows come out 0, hit counter = owned rows); stale markers (host path); wrong staged hashes every 7th
     row; only even chunks published.
  C. the patched Engram methods, step by step (early layer 0 on its side stream, at-use layer 1), bit-exact vs the
     image's lookup: STEPS free-running steps (T alternating 16384 / 12000, varying hashes, the worker racing the
     early lookup); all-at-use after the worker drained (hit counters = all owned rows); worker held (stale markers,
     host path); busy slots (third step with both slots in flight -> image path); a small step (< MIN tokens ->
     image path). Last (after D): an injected worker error -> outputs still exact, prefetch off, later steps image path.
  D. timing at 16384 tokens: the image's lookup per layer (inline / side stream) and both layers concurrently on their
     side streams (the image's schedule); staged lookup all hits; CPU gather per layer for backend x THREADS_LIST
     (GB/s of rows); upload bandwidth (VMM device copy vs pinned H2D); worker gather+upload per layer-step; and a
     step emulation: LAYERS_EMU (40) decoder layers of LAYER_MS (6.5) ms of bf16 GEMMs, Engram at layers 1 and 14,
     compute only vs the image vs prefetch (EARLY=1) vs prefetch (EARLY=0); exposed = step - compute-only.
Env: TABLE_GIB (16), TABLE (vmm | pinned), TS, STEPS (16), REPS (10), THREADS_LIST (4,8,16), LAYERS_EMU (40),
LAYER_MS (6.5), SEED (0); VPD_P_ENGRAM_PREFETCH_* pass through to the module (defaults as in the engine).
"""
import os
import sys
import time

os.environ["VPD_P_ENGRAM_PREFETCH"] = "1"
os.environ.setdefault("VPD_P_ENGRAM_PREFETCH_LOG_EVERY", "1000000")
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import p_engram_prefetch as P  # noqa: E402  (installs the import hook before the Engram module loads)

from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

COLS, DIM, BLOCK, SB = 24, 256, 32, 8
CAP = 16384
TABLE_GIB = float(os.environ.get("TABLE_GIB", "16"))
TABLE = os.environ.get("TABLE", "vmm")
TS = [int(s) for s in os.environ.get("TS", "16384,5000,500").split(",")]
STEPS = int(os.environ.get("STEPS", "16"))
REPS = int(os.environ.get("REPS", "10"))
THREADS_LIST = [int(s) for s in os.environ.get("THREADS_LIST", "4,8,16").split(",")]
LAYERS_EMU = int(os.environ.get("LAYERS_EMU", "40"))
LAYER_MS = float(os.environ.get("LAYER_MS", "6.5"))
SEED = int(os.environ.get("SEED", "0"))
ENGRAM_AT = (1, 14)
dev = torch.device("cuda", 0)
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def med(xs):
    return float(np.median(xs))


print(f"device {torch.cuda.get_device_name()}  torch {torch.__version__}  pid {os.getpid()}", flush=True)
try:
    import vllm.models.deepseek_v41.common.engram as E
except Exception as e:  # noqa: BLE001
    print(f"RESULT FAIL (import of the Engram module: {e!r})")
    sys.exit(1)

# ---- tables
ROWS = int(TABLE_GIB * 2**30) // (DIM + SB)
ROWS -= ROWS % COLS
NBYTES = ROWS * (DIM + SB)


def make_table(seed):
    kind = TABLE
    cpu = gpu = None
    if kind == "vmm":
        try:
            from vllm.models.deepseek_v41.amd.ops import engram_host_table as eht

            handles, fds, padded = eht._create_table(NBYTES)
            try:
                cpu, gpu = eht._map_table(eht.ExportedHostTable(padded, ""), NBYTES, fds, handles)
            finally:
                eht._close(fds)
                eht._release(handles)
        except Exception as e:  # noqa: BLE001
            print(f"note: HIP VMM table unavailable ({e!r}); pinned memory instead", flush=True)
            kind = "pinned"
    if kind == "pinned":
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        cpu = torch.empty(NBYTES, dtype=torch.uint8, pin_memory=True)
        gpu = get_accelerator_view_from_cpu_tensor(cpu)
    g = torch.Generator(device=dev).manual_seed(seed)
    wb = ROWS * DIM
    step = 1 << 30
    for o in range(0, wb, step):
        n = min(step, wb - o)
        r = torch.randint(0, 256, (n,), dtype=torch.uint8, device=dev, generator=g)
        r[(r & 0x7F) == 0x7F] -= 1  # no E4M3 NaN codes (real tables have none); every other code incl. +-0
        gpu[o:o + n].copy_(r)
    gpu[wb:].copy_(torch.randint(120, 134, (NBYTES - wb,), dtype=torch.uint8, device=dev, generator=g))
    torch.cuda.synchronize()
    split = (lambda t: (t[:wb].view(torch.float8_e4m3fn).view(ROWS, DIM), t[wb:].view(ROWS, SB)))
    return split(cpu), split(gpu), kind


def make_emb(cpu_views, gpu_views):
    emb = E.ParallelEngramEmbedding.__new__(E.ParallelEngramEmbedding)
    torch.nn.Module.__init__(emb)
    emb.packed_fp4, emb.row_bytes, emb.dim, emb.block_size = False, DIM, DIM, BLOCK
    emb.tp_size = emb.dp_size = 1
    emb.n_hash_cols = emb.part_n_hash_cols = COLS
    emb.head_start = 0
    emb.cpu_offload, emb.dp_shared_memory, emb.use_thp = True, True, False
    emb.peer_rows, emb._peer_group = 0, None
    emb.part_num_embeddings = ROWS
    emb.vocab_start_idx, emb.vocab_end_idx = 0, ROWS
    emb._views = emb._view_src = None
    emb._num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    emb.weight, emb.weight_scale_inv = cpu_views
    # As DPSharedEngramStorage with HIP VMM: 2 MiB GPU pages (no sorted lookups), GPU views of the shared table.
    emb._shared_memory = SimpleNamespace(huge_pages=True, get_views=lambda w, s: gpu_views)
    return emb


def make_layer(idx, emb):
    layer = E.Engram.__new__(E.Engram)
    torch.nn.Module.__init__(layer)
    layer.layer_hash_index, layer.use_sequence_parallel = idx, False
    layer.embed_tokens = emb
    with torch.device(dev):
        layer._init_staging(CAP, DIM)
    return layer


t0 = time.perf_counter()
tables = [make_table(SEED + 11 * i) for i in range(2)]
print(f"tables: 2 x {ROWS} rows x ({DIM} + {SB}) B = 2 x {NBYTES / 2**30:.1f} GiB in {tables[0][2]} host memory, "
      f"filled in {time.perf_counter() - t0:.1f} s", flush=True)
embs = [make_emb(c, g) for c, g, _ in tables]
t0 = time.perf_counter()
layers = [make_layer(i, embs[i]) for i in range(2)]
print(f"layers built + registered in {time.perf_counter() - t0:.1f} s", flush=True)

# ---- A
check(hasattr(E.Engram.prepare_embeddings, "_vpd_orig") and hasattr(E.Engram._ready_rows, "_vpd_orig")
      and hasattr(E.Engram._init_staging, "_vpd_orig"), "A: Engram._init_staging / prepare_embeddings / _ready_rows wrapped")
M = P._MGR
check(M is not None and M.broken is None, f"A: prefetch manager running ({None if M is None else M.broken})")
if M is None:
    print("RESULT FAIL (no manager)")
    sys.exit(1)
check(sorted(M.layers) == [0, 1], f"A: both Engram layers registered ({sorted(M.layers)})")
if fails:
    print("RESULT FAIL (patch / registration)")
    sys.exit(1)
L = [M.layers[0], M.layers[1]]
print(f"   worker {M.info}; host staging {L[0].host_kind}; early layers {[l.idx for l in L if l.early]}; "
      f"chunk {P._CHUNK} tokens; staged loads '{P._CACHE}'", flush=True)
orig_prepare = E.Engram.prepare_embeddings._vpd_orig
orig_ready = E.Engram._ready_rows._vpd_orig


def make_hashes(T, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    bucket = ROWS // COLS
    col = torch.arange(COLS, device=dev, dtype=torch.int64) * bucket
    h = torch.randint(0, bucket, (T, 2, COLS), device=dev, generator=g) + col
    h[::97, :, 3] = -1  # dead (image tokens / profile runs)
    h[5::211, :, 7] = ROWS + 11  # outside the table
    return h.to(torch.int32)


def reference(h):
    outs = []
    for i in range(2):
        out = torch.empty(h.shape[0], COLS, DIM, dtype=torch.bfloat16, device=dev)
        embs[i].lookup(h[:, i], out)
        outs.append(out)
    torch.cuda.synchronize()
    return outs


# ---- B: kernel level
def staging(i, hl, token, T):
    flat = hl.contiguous().view(-1)
    owned = (flat >= 0) & (flat < ROWS)
    loc = flat.clamp(0, ROWS - 1).long()
    _, (gw, gs), _ = tables[i]
    nch = -(-T // P._CHUNK)
    d = {
        "val": gw.view(torch.uint8)[loc].contiguous(),
        "scl": gs[loc].contiguous(),
        "ids": torch.where(owned, flat, torch.full_like(flat, -1)).contiguous(),
        "ready": torch.full((nch,), token, dtype=torch.int64, device=dev),
    }
    return d, owned


def launch(i, hl, d, token, bg):
    out = torch.full((hl.shape[0], COLS, DIM), float("nan"), dtype=torch.bfloat16, device=dev)
    stats = torch.zeros(2, dtype=torch.int64, device=dev)
    s = torch.cuda.Stream() if bg else torch.cuda.current_stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        P._launch(embs[i], hl, out, d, token, bg, stats, True)
    torch.cuda.synchronize()
    return out, stats.tolist()


print("B: prefetch-aware kernel vs the image's lookup", flush=True)
for T in TS:
    h = make_hashes(T, SEED + T)
    ref = reference(h)
    for bg in (True, False):
        i = 0 if bg else 1
        hl, r = h[:, i], ref[i].view(-1, DIM)
        tag = f"T {T} {'side stream' if bg else 'inline'}"
        token = 7
        d, owned = staging(i, hl, token, T)
        n_owned = int(owned.sum())
        out, st = launch(i, hl, d, token, bg)
        check(same(out, ref[i]) and st == [n_owned, 0], f"B: {tag}: all staged -> exact, staged {st[0]}/{n_owned}")
        z = dict(d, val=torch.zeros_like(d["val"]))
        out, st = launch(i, hl, z, token, bg)
        o = out.view(-1, DIM)
        check(int(o[owned].view(torch.int16).abs().sum()) == 0 and same(o[~owned], r[~owned]) and st[0] == n_owned
              and int(r[owned].view(torch.int16).ne(0).sum()) > 0,
              f"B: {tag}: zeroed staging is what owned rows read (staged {st[0]}/{n_owned})")
        out, st = launch(i, hl, z, token + 1, bg)
        check(same(out, ref[i]) and st == [0, n_owned], f"B: {tag}: stale markers -> host table, exact")
        wrong = dict(d, ids=d["ids"].clone(), val=d["val"].clone())
        wrong["ids"][::7] += 1
        wrong["val"][::7] = 0
        n_wrong = int(owned[::7].sum())
        out, st = launch(i, hl, wrong, token, bg)
        check(same(out, ref[i]) and st == [n_owned - n_wrong, n_wrong], f"B: {tag}: wrong staged hashes -> exact")
        part = dict(z, ready=z["ready"].clone())
        part["ready"][1::2] = token - 1
        rows_chunk = torch.arange(T * COLS, device=dev) // COLS // P._CHUNK
        even = owned & (rows_chunk % 2 == 0)
        out, st = launch(i, hl, part, token, bg)
        o = out.view(-1, DIM)
        check(int(o[even].view(torch.int16).abs().sum()) == 0 and same(o[~even], r[~even])
              and st[0] == int(even.sum()), f"B: {tag}: only even chunks published -> exactly those rows staged")


# ---- C: the patched Engram methods
def stats_now():
    torch.cuda.synchronize()
    return [l.d_stats.tolist() for l in L]


def run_step(h, drain=False):
    for lay in layers:
        lay.prepare_embeddings(h[:, lay.layer_hash_index])
    if drain:
        M.drain()
    outs = [lay._ready_rows(h.shape[0]).clone() for lay in layers]
    torch.cuda.synchronize()
    return outs


def run_orig(h):
    for lay in layers:
        orig_prepare(lay, h[:, lay.layer_hash_index])
    outs = [orig_ready(lay, h.shape[0]).clone() for lay in layers]
    torch.cuda.synchronize()
    return outs


def owned_rows(h):
    return [int(((h[:, i] >= 0) & (h[:, i] < ROWS)).sum()) for i in range(2)]


print("C: patched Engram methods vs the image's lookup", flush=True)
ok, s0 = True, stats_now()
for k in range(STEPS):
    T = 16384 if k % 2 == 0 else 12000
    h = make_hashes(T, SEED + 1000 + k)
    ref = reference(h)
    outs = run_step(h)
    ok &= all(same(a, b) for a, b in zip(outs, ref))
s1 = stats_now()
frac = [f"L{i} {100.0 * (s1[i][0] - s0[i][0]) / max(1, s1[i][0] - s0[i][0] + s1[i][1] - s0[i][1]):.1f}%"
        for i in range(2)]
check(ok, f"C: {STEPS} free-running steps (16384 / 12000 tokens) exact; rows read from staging: {', '.join(frac)}")
M.drain()

for l in L:
    l.early = False
h = make_hashes(16384, SEED + 2000)
ref = reference(h)
s0 = stats_now()
outs = run_step(h, drain=True)
s1 = stats_now()
own = owned_rows(h)
hits = [s1[i][0] - s0[i][0] for i in range(2)]
check(all(same(a, b) for a, b in zip(outs, ref)) and hits == own,
      f"C: all at use after the worker drained: exact, staged rows {hits} = owned {own}")
L[0].early = True

M.hold.set()
h = make_hashes(16384, SEED + 2001)
ref = reference(h)
s0 = stats_now()
outs = run_step(h)
s1 = stats_now()
hits = [s1[i][0] - s0[i][0] for i in range(2)]
check(all(same(a, b) for a, b in zip(outs, ref)) and hits == [0, 0], f"C: worker held: host path, exact (staged {hits})")
busy0 = M.n["busy"]
h2, h3 = make_hashes(16384, SEED + 2002), make_hashes(16384, SEED + 2003)
r2, r3 = reference(h2), reference(h3)
o2, o3 = run_step(h2), run_step(h3)
check(all(same(a, b) for a, b in zip(o2 + o3, r2 + r3)) and M.n["busy"] == busy0 + 1,
      f"C: both slots in flight -> third step takes the image path (busy {M.n['busy'] - busy0}), exact")
M.hold.clear()
M.drain()

small0 = M.n["small"]
h = make_hashes(1000, SEED + 2004)
ref = reference(h)
outs = run_step(h)
check(all(same(a, b) for a, b in zip(outs, ref)) and M.n["small"] == small0 + 1,
      f"C: 1000-token step (< {P._MIN}) takes the image path, exact")
outs = run_orig(make_hashes(16384, SEED + 2005))
check(True, "C: the image's methods still run on registered layers (used as the timing reference)")

# ---- D: timing
print("D: timing at 16384 tokens", flush=True)
T = 16384
HS = [make_hashes(T, SEED + 3000 + k) for k in range(4)]


def ev_time(fn, reps=REPS, stream=None):
    ts = []
    for k in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        fn(k)
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return med(ts)


out = torch.empty(T, COLS, DIM, dtype=torch.bfloat16, device=dev)
side = torch.cuda.Stream()


def img_side(k):
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        embs[0].lookup(HS[k % 4][:, 0], out, background=True)
    torch.cuda.current_stream().wait_stream(side)


t_inline = ev_time(lambda k: embs[0].lookup(HS[k % 4][:, 0], out))
t_side = ev_time(img_side)


def img_both(k):
    for lay in layers:
        orig_prepare(lay, HS[k % 4][:, lay.layer_hash_index])
    for lay in layers:
        orig_ready(lay, T)


t_both = ev_time(img_both)
print(f"   image lookup, one layer: inline (full grid) {t_inline:.2f} ms, side stream (half grid) {t_side:.2f} ms; "
      f"both layers on their side streams (the image's schedule) {t_both:.2f} ms", flush=True)

for l in L:
    l.early = False
run_step(HS[0], drain=True)
st = M.step
t_staged = ev_time(lambda k: P._launch(embs[0], HS[0][:, 0], out, L[0].dev[st.slot.i], st.token, False,
                                       M.stats_dummy, False))
L[0].early = True
print(f"   staged lookup, one layer, all rows staged: {t_staged:.3f} ms", flush=True)

lay, R = L[0], T * COLS
hb = lay.host[st.slot.i]
w, s = lay.table_np()
gb = R * (DIM + SB) / 1e9
lines = []


def gather_sweep():
    # On the worker thread (its NUMA affinity; Numba's workqueue layer must not be driven from two threads).
    for backend in ("numba", "numpy"):
        for n in THREADS_LIST:
            g, _, name = P._build_gather(backend, n)
            if backend == "numba" and not name.startswith("numba"):
                lines.append("   gather: Numba unavailable in this image")
                break
            g(hb["hash"], lay.vs, lay.ve, w, s, hb["val"], hb["scl"], hb["ids"], 0, R)
            ts = []
            for _ in range(3):
                t1 = time.perf_counter()
                g(hb["hash"], lay.vs, lay.ve, w, s, hb["val"], hb["scl"], hb["ids"], 0, R)
                ts.append(time.perf_counter() - t1)
            lines.append(f"   CPU gather {name}: {1e3 * med(ts):.2f} ms per layer-step ({gb / med(ts):.1f} GB/s)")
    try:
        import numba

        numba.set_num_threads(min(P._THREADS, numba.config.NUMBA_NUM_THREADS))  # the worker's setting again
    except Exception:  # noqa: BLE001
        pass


def gather_sweep_safe():
    try:
        gather_sweep()
    except Exception as e:  # noqa: BLE001  (a failure here must not turn the manager off)
        lines.append(f"   gather sweep failed: {e!r}")


M.q.put(("call", gather_sweep_safe))
M.q.join()
print("\n".join(lines) if lines else "   gather sweep failed (see the worker error above)", flush=True)
staged_ok = np.array_equal(hb["ids"][:R], np.where((hb["hash"][:R] >= 0) & (hb["hash"][:R] < ROWS), hb["hash"][:R], -1))
check(staged_ok, "D: CPU gather wrote the expected staged hashes")

dst = torch.empty(R, DIM, dtype=torch.uint8, device=dev)
srcs = [(f"{lay.host_kind} staging", hb["val_x"][:R])]
if lay.host_kind != "pinned":
    srcs.append(("pinned H2D", torch.empty(R, DIM, dtype=torch.uint8, pin_memory=True)))
for name, src in srcs:
    t = ev_time(lambda k: dst.copy_(src, non_blocking=True), reps=5)
    print(f"   upload {R * DIM / 1e6:.0f} MB from {name}: {t:.2f} ms ({R * DIM / 1e6 / t:.1f} GB/s)", flush=True)

w0 = dict(M.w)
for k in range(4):
    run_step(HS[k], drain=True)
ls = max(1, M.w["layer_steps"] - w0.get("layer_steps", 0))
print(f"   worker per layer-step (engine path): gather+upload {(M.w['work_us'] - w0.get('work_us', 0)) / 1e3 / ls:.2f}"
      f" ms, hash wait {(M.w['hash_wait_us'] - w0.get('hash_wait_us', 0)) / 1e3 / ls:.2f} ms; prefault "
      f"{M.w['prefault_layers']} layers in {M.w['prefault_ms'] / 1e3:.1f} s", flush=True)

A = torch.randn(4096, 5120, dtype=torch.bfloat16, device=dev)
B = torch.randn(5120, 5120, dtype=torch.bfloat16, device=dev)
Cm = torch.empty(4096, 5120, dtype=torch.bfloat16, device=dev)
t_mm = ev_time(lambda k: [torch.mm(A, B, out=Cm) for _ in range(20)], reps=5) / 20
K = max(1, round(LAYER_MS / t_mm))


def emu(mode, k):
    h = HS[k % 4]
    if mode == "image":
        for lay in layers:
            orig_prepare(lay, h[:, lay.layer_hash_index])
    elif mode != "compute":
        for lay in layers:
            lay.prepare_embeddings(h[:, lay.layer_hash_index])
    for d in range(LAYERS_EMU):
        if mode != "compute" and d in ENGRAM_AT:
            lay = layers[ENGRAM_AT.index(d)]
            (orig_ready if mode == "image" else E.Engram._ready_rows)(lay, T)
        for _ in range(K):
            torch.mm(A, B, out=Cm)


res = {}
modes = ("compute", "image", "prefetch EARLY=1", "prefetch EARLY=0")
for mode in modes:
    res[mode] = []
s0 = stats_now()
for r in range(REPS + 1):
    for mode in modes:
        if mode.startswith("prefetch"):
            L[0].early = mode.endswith("1")
        t = ev_time(lambda k, mode=mode: emu(mode, r), reps=1)
        if r:
            res[mode].append(t)
L[0].early = True
s1 = stats_now()
base = med(res["compute"])
print(f"   step emulation: {LAYERS_EMU} layers x {K} GEMMs ({K * t_mm:.2f} ms/layer), Engram at {ENGRAM_AT}:", flush=True)
for mode in modes:
    print(f"     {mode:18s} {med(res[mode]):8.2f} ms   exposed {med(res[mode]) - base:+6.2f} ms", flush=True)
frac = [f"L{i} {100.0 * (s1[i][0] - s0[i][0]) / max(1, s1[i][0] - s0[i][0] + s1[i][1] - s0[i][1]):.1f}%"
        for i in range(2)]
print(f"   rows read from staging during the prefetch runs: {', '.join(frac)}", flush=True)
print(f"   saving per step vs the image: EARLY=1 {med(res['image']) - med(res['prefetch EARLY=1']):+.2f} ms, "
      f"EARLY=0 {med(res['image']) - med(res['prefetch EARLY=0']):+.2f} ms", flush=True)
M.report()

# ---- C (last): worker failure
M.drain()


def boom(*a, **k):
    raise RuntimeError("injected gather failure")


M.gather = boom
h = make_hashes(16384, SEED + 4000)
ref = reference(h)
outs = run_step(h)
M.q.join()
check(all(same(a, b) for a, b in zip(outs, ref)) and M.broken is not None and "injected" in M.broken,
      f"C: worker error -> exact outputs, prefetch off ({M.broken})")
off0 = M.n["off"]
h = make_hashes(16384, SEED + 4001)
ref = reference(h)
outs = run_step(h)
check(all(same(a, b) for a, b in zip(outs, ref)) and M.n["off"] == off0 + 1, "C: after the error: image path, exact")
M.close()
print("RESULT " + ("PASS" if not fails else f"FAIL ({len(fails)}: {fails[:3]})"))
sys.exit(0 if not fails else 1)
