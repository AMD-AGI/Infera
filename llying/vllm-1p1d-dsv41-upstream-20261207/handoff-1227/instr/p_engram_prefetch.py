"""Prefill Engram host-row prefetch: a ROCm runtime backport of vllm#64500 (open, "Prefetch CPU-offloaded Engram rows
for eager prefill", `--engram-config.host_prefetch_threads N`, upstream CUDA-only) for our 9c1d45c2 snapshot
(12-02, crusoe; analysis/p-engram-prefetch.zh-CN.md, vllm-feature-survey #10).

What. DSV4.1-Flash has Engram on decoder layers 1 and 14 (layer_hash_index 0 / 1): 24 hash columns per token, each a
256-byte FP8 row + 8 scale bytes from a 94.4 GiB table per layer. P runs `--engram-config {"cpu_offload": true}`, DP2
(dp_shared_memory resolves to True) with VLLM_ROCM_ENGRAM_HIP_VMM=1: one copy of the tables in HIP VMM host memory on
the GPUs' NUMA node, mapped into each rank's GPU (2 MiB pages) and CPU (mmap of the dmabuf FDs). Eager prefill, up to
16,384 tokens per rank -> 393,216 random rows (~104 MB) per layer per step. In the image, at the start of every
forward (model.forward -> Engram.prepare_embeddings -> _start_prefetch), each Engram layer launches
_engram_lookup_kernel on its own side stream with half the CUs (ROCm never runs it inline:
_engram_lookup_thresholds -> (32768, None)); the GPU reads every row from host memory over PCIe; the layer waits for
its event when it runs (_ready_rows). Our P traces: 3.5-6.8 ms per call on healthy nodes, 14-70 ms on nodes whose
VMM host memory came from fragmented memory (LOG.zh-CN.md, d01/d03/d04/d05).

vllm#64500 (CUDA): a background worker hashes the prompt tokens on the CPU (Numba), gathers the rows from the host table
with CPU threads into pinned staging, copies them to a GPU staging slot in 4096-token chunks (copy engine, sequential)
and publishes a per-layer marker; every Engram layer looks up at use (inline), reading a staged row when the marker
and the row's hash match, the host table otherwise (bit-exact either way, the main thread never waits).

Port (what differs from the PR, and why):
  - Hashes: the PR hashes on the CPU from scheduler token ids (GPUModelRunner hooks, request tracking). Here the
    worker takes the hashes the GPU has already computed (NgramHashState) by a 1.5 MB device->host copy per layer on a
    side stream at prepare_embeddings: no runner hooks, bit-identical hashes by construction; the worker starts when
    the GPU reaches the hash kernel instead of before input preparation.
  - Schedule: the first VPD_P_ENGRAM_PREFETCH_EARLY (default 1) Engram layers keep the image's ROCm schedule (side
    stream at forward start) with the prefetch-aware kernel: rows whose chunk has landed are read from the GPU
    staging, the others from the host table, re-checked per tile, so the lookup can only get faster than the image's
    and is never moved onto the critical path. Later layers (layer 14) look up at use, inline, from the staging (the
    PR's schedule; they have ~80 ms of decoder layers to land). EARLY=0 is the PR's schedule for every layer.
  - Markers: one int64 per VPD_P_ENGRAM_PREFETCH_CHUNK (default 2048) tokens instead of one per layer, set by a tiny
    fill kernel on the upload stream after that chunk's copies, so a running lookup picks up each chunk as it lands.
  - Coherence (AMD): staging may be written by DMA while a lookup runs on another XCD; the marker, staged ids, values
    and scales are read with cache_modifier ".cv" (VPD_P_ENGRAM_PREFETCH_CACHE: cv | cg | none) and with separate
    masked loads from the host loads, which keep the image's cache policy. Same arithmetic as the image's kernel.
  - Host staging in HIP VMM host memory (the Engram helpers, as instr/uva_vmm.py does) instead of pinned memory:
    hipHostMalloc pages are KFD userptr and compaction under them evicts the GPU queues (R13); upload = device copy
    from the GPU view. VPD_P_ENGRAM_PREFETCH_HOST=pinned uses torch pinned memory + H2D copies instead.
  - The worker also pre-faults its CPU mapping of the tables at startup (VPD_P_ENGRAM_PREFETCH_PREFAULT=1): TTM maps
    them lazily with 4 KiB PTEs, and DP rank 1 never touched them (rank 0 loads the weights).
  - CPU gather: Numba nogil prange (as the PR) on VPD_P_ENGRAM_PREFETCH_THREADS (default 8) threads pinned to the GPU's
    NUMA node (VPD_P_ENGRAM_PREFETCH_NUMA=1); if Numba is missing or fails to compile: numpy.take on a thread pool
    (VPD_P_ENGRAM_PREFETCH_BACKEND=numpy forces it).
  - Not ported: config flags / validation (env-gated here), sleep / discard draining (unused), sorted lookups (only
    the /dev/shm fallback table sorts; such a table keeps the image's path), MXFP4 packed output, TP / DP-sharded /
    peer tables (registration refuses them).

Eligibility per step: total tokens of the step (hash_ids rows) in [VPD_P_ENGRAM_PREFETCH_MIN_TOKENS (2048),
max_num_batched_tokens], not capturing, a free staging slot (2 slots alternate; a slot whose previous step the worker
has not finished -> "busy" -> the image's path for the whole step). Profile runs (dummy hashes, all -1) take the path
too and compile the kernel. Memory per rank: 2 slots x 2 layers x 16,384 x 24 x (256 + 8 + 4) B = 422 MB of GPU memory
(allocated in Engram.__init__, so the memory profiler sees it) and the same + 3 MB of host memory.

Fallbacks (always the image's results): the module file must be the snapshot's (git blob below;
VPD_P_ENGRAM_PREFETCH_ANY_BASE=1 skips the check); a layer that is not an unsharded, unsorted, CPU-offloaded TP1
table keeps the image's methods; a kernel launch failure (e.g. compile) runs the image's lookup for that call (once
more without the hit counters, then the prefetch turns off); a worker error turns the prefetch off for the process
(markers of that step are never published, so running lookups read the host table). Bit-exact: a staged row is the
same bytes as the host row whose hash it carries, decoded by the same operations.

Logs (stderr): one "[p_engram_prefetch] patched ..." line per process that imports the Engram module; one
"registered" line per Engram layer per worker; every VPD_P_ENGRAM_PREFETCH_LOG_EVERY (500) steps and on the first two
prefetched steps a counter line: steps (prefetched / small / busy / ...), worker layer-steps, staged rows, per
layer-step hash wait / slot wait / gather+upload ms, kernel rows read from staging vs host table per layer
(VPD_P_ENGRAM_PREFETCH_STATS=1: two atomics per tile). Loaded through p_engram_prefetch.pth; does nothing unless
VPD_P_ENGRAM_PREFETCH=1. Prefill only: set it in P_ENV_X, never on decode (decode steps are below the threshold or
captured anyway).
"""

import os
import sys
import threading
import time

_ON = os.environ.get("VPD_P_ENGRAM_PREFETCH") == "1"


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


_THREADS = max(1, _env_int("VPD_P_ENGRAM_PREFETCH_THREADS", 8))
_MIN = max(1, _env_int("VPD_P_ENGRAM_PREFETCH_MIN_TOKENS", 2048))
_EARLY = max(0, _env_int("VPD_P_ENGRAM_PREFETCH_EARLY", 1))
_CHUNK = max(64, _env_int("VPD_P_ENGRAM_PREFETCH_CHUNK", 2048))
_BACKEND = os.environ.get("VPD_P_ENGRAM_PREFETCH_BACKEND", "numba")
_HOST = os.environ.get("VPD_P_ENGRAM_PREFETCH_HOST", "vmm")
_CACHE = {"cv": ".cv", "cg": ".cg", "none": ""}.get(os.environ.get("VPD_P_ENGRAM_PREFETCH_CACHE", "cv"), ".cv")
_STATS = os.environ.get("VPD_P_ENGRAM_PREFETCH_STATS", "1") == "1"
_NUMA = os.environ.get("VPD_P_ENGRAM_PREFETCH_NUMA", "1") == "1"
_PREFAULT = os.environ.get("VPD_P_ENGRAM_PREFETCH_PREFAULT", "1") == "1"
_LOG_EVERY = max(1, _env_int("VPD_P_ENGRAM_PREFETCH_LOG_EVERY", 500))
_ANY_BASE = os.environ.get("VPD_P_ENGRAM_PREFETCH_ANY_BASE") == "1"
_TARGET = "vllm.models.deepseek_v41.common.engram"
# git blob of vllm/models/deepseek_v41/common/engram.py in the 9c1d45c2 snapshot (= the image).
_BASE_BLOB = "1d007ce422e5c4ad3693d683c4744fdf08fa61b5"
_MAX_LAYERS = 8
_ALIGN = 4096
_find_guard = threading.local()
_logged = set()
_MGR = None  # the process's _Manager, created by the first registered layer
_M = None  # the patched module
_KERNEL = None


def _log(msg):
    sys.stderr.write(f"[p_engram_prefetch] {msg}\n")
    sys.stderr.flush()


def _log_once(key, msg):
    if key not in _logged and len(_logged) < 64:
        _logged.add(key)
        _log(msg)


def _blob(path):
    """git blob id of a file (what `git hash-object` prints)."""
    import hashlib

    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Lookup kernel: the image's _engram_lookup_kernel (unsorted, BF16 output, no peer rows) plus the staged-row select.


def _kernel():
    """Build the prefetch-aware lookup kernel once (Triton resolves `tl` from this module's globals)."""
    global _KERNEL, tl, triton
    if _KERNEL is not None:
        return _KERNEL
    from vllm.triton_utils import tl as _tl
    from vllm.triton_utils import triton as _triton

    tl, triton = _tl, _triton

    @triton.jit(
        do_not_specialize=["pf_token", "vocab_start", "vocab_end", "num_rows", "ids_stride_t", "ids_stride_h", "GRID"]
    )
    def _vpd_engram_lookup_kernel(
        weight,
        scales,
        ids,
        out,
        pf_values,
        pf_scales,
        pf_ids,
        pf_ready,
        pf_token,
        stats,
        vocab_start,
        vocab_end,
        num_rows,
        ids_stride_t,
        ids_stride_h,
        GRID,
        HEAD_START: tl.constexpr,
        LOCAL_HEADS: tl.constexpr,
        TOTAL_HEADS: tl.constexpr,
        DIM: tl.constexpr,
        QUANT_BLOCK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        PACKED_FP4: tl.constexpr,
        SOFTWARE_FP8: tl.constexpr,
        CHUNK_TOKENS: tl.constexpr,
        STATS: tl.constexpr,
        STAGED_CACHE: tl.constexpr,
    ):
        """_engram_lookup_kernel's unsorted BF16 path. A row is read from the GPU staging (`pf_*`, indexed like the
        output row) when the marker of its token chunk equals `pf_token` and the staged hash equals the row's hash,
        from the host table otherwise. Same decode arithmetic as the image's kernel, so the output is bit-identical."""
        cols = tl.arange(0, DIM)
        scale_cols = cols // QUANT_BLOCK
        ROW_BYTES: tl.constexpr = DIM // 2 if PACKED_FP4 else DIM
        SCALE_BYTES: tl.constexpr = DIM // QUANT_BLOCK
        for base in tl.range(tl.program_id(0) * BLOCK_R, num_rows, GRID * BLOCK_R):
            rows = base + tl.arange(0, BLOCK_R)
            valid = rows < num_rows
            head = HEAD_START + rows % LOCAL_HEADS
            token = (rows // LOCAL_HEADS).to(tl.int64)
            index = tl.load(
                ids + token * ids_stride_t + head * ids_stride_h,
                mask=valid & (head < TOTAL_HEADS),
                other=-1,
            ).to(tl.int64)
            dst = rows
            owned = valid & (head < TOTAL_HEADS)
            owned &= (index >= vocab_start) & (index < vocab_end)
            local = index - vocab_start
            local = tl.where(owned, local, 0)
            # Re-read per tile: chunks uploaded mid-lookup serve the later tiles.
            marker = tl.load(pf_ready + token // CHUNK_TOKENS, mask=owned, other=-1, cache_modifier=".cv")
            ready = owned & (marker == pf_token)
            srow = rows.to(tl.int64)
            staged = tl.load(pf_ids + srow, mask=ready, other=-1, cache_modifier=STAGED_CACHE)
            hit = ready & (staged.to(tl.int64) == index)
            miss = owned & ~hit
            hit2 = hit[:, None]
            # Both sources are read as bytes (uint8 pointers) and selected before decoding: the decode below is the
            # image kernel's, on the same bytes, with one byte tile live (no extra fp32 tile).
            row_weight = weight + local * ROW_BYTES
            row_scales = scales + local * SCALE_BYTES
            pf_row = pf_values + srow * ROW_BYTES
            pf_srow = pf_scales + srow * SCALE_BYTES
            if PACKED_FP4:
                wcols = cols // 2
            else:
                wcols = cols
            hv = tl.load(row_weight[:, None] + wcols[None, :], mask=miss[:, None], other=0)
            sv = tl.load(pf_row[:, None] + wcols[None, :], mask=hit2, other=0, cache_modifier=STAGED_CACHE)
            raw = tl.where(hit2, sv, hv)
            if PACKED_FP4:
                # Even column in the low nibble. E2M1 magnitude with e = bits 2:1,
                # m = bit 0: m * 0.5 if e == 0, else (2 + m) * 2**(e - 2).
                byte = raw.to(tl.int32)
                nib = tl.where(cols[None, :] % 2 == 0, byte & 0xF, (byte >> 4) & 0xF)
                e = (nib & 0x7) >> 1
                m = (nib & 0x1).to(tl.float32)
                pow2 = ((e - 2 + 127) << 23).to(tl.float32, bitcast=True)
                mag = tl.where(e == 0, m * 0.5, (2.0 + m) * pow2)
                decoded = tl.where((nib & 0x8) != 0, -mag, mag).to(tl.float32)
            elif SOFTWARE_FP8:
                # E4M3: a normal code's exponent and mantissa shift into the
                # fp32 fields (bias 7 -> 127); a subnormal code is m * 2^-9.
                code = raw.to(tl.int32)
                magnitude = code & 0x7F
                normal = ((magnitude << 20) + (120 << 23)).to(tl.float32, bitcast=True)
                subnormal = (magnitude & 7).to(tl.float32) * 0.001953125
                decoded = tl.where(magnitude < 8, subnormal, normal)
                decoded = tl.where((code & 0x80) != 0, -decoded, decoded)
            else:
                # The image loads these bytes through a float8_e4m3fn (float8e4nv) pointer and converts to fp32.
                decoded = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            hs = tl.load(row_scales[:, None] + scale_cols[None, :], mask=miss[:, None], other=0)
            ss = tl.load(pf_srow[:, None] + scale_cols[None, :], mask=hit2, other=0, cache_modifier=STAGED_CACHE)
            # ue8m0 is a power of two, so its byte *is* the fp32 exponent field.
            scale = (tl.where(hit2, ss, hs).to(tl.int32) << 23).to(tl.float32, bitcast=True)
            tl.store(
                out + dst[:, None] * DIM + cols[None, :],
                (decoded * scale).to(tl.bfloat16),
                mask=valid[:, None],
            )
            if STATS:
                tl.atomic_add(stats, tl.sum(hit.to(tl.int64), axis=0))
                tl.atomic_add(stats + 1, tl.sum(miss.to(tl.int64), axis=0))

    _KERNEL = _vpd_engram_lookup_kernel
    return _KERNEL


def _launch(emb, indices, out, dev, token, background, stats, use_stats=True, cache=None):
    """ParallelEngramEmbedding.lookup's launch (unsorted, BF16 out) with the staging `dev` of one slot / layer."""
    import torch
    from vllm.platforms import current_platform

    kernel = _kernel()
    rows = indices.shape[0] * emb.part_n_hash_cols
    if not rows:
        return
    weight, scales = emb._storage()
    ids_stride_t, ids_stride_h = indices.stride()
    # The image's grid: a persistent grid near the SM count (halved on the side stream), 128-row tiles once the
    # rows fill it.
    max_grid = emb._num_sms // 2 if background else emb._num_sms
    block_r = 128 if rows >= 128 * max_grid else 16
    grid = min(-(-rows // block_r), max_grid)
    software_fp8 = not emb.packed_fp4 and not current_platform.has_device_capability(89)
    kernel[(grid,)](
        weight.view(torch.uint8),  # bytes for every format; the kernel decodes them as the image's does
        scales,
        indices,
        out,
        dev["val"],
        dev["scl"],
        dev["ids"],
        dev["ready"],
        token,
        stats,
        emb.vocab_start_idx,
        emb.vocab_end_idx,
        rows,
        ids_stride_t,
        ids_stride_h,
        grid,
        HEAD_START=emb.head_start,
        LOCAL_HEADS=emb.part_n_hash_cols,
        TOTAL_HEADS=emb.n_hash_cols,
        DIM=emb.dim,
        QUANT_BLOCK=emb.block_size,
        BLOCK_R=block_r,
        PACKED_FP4=emb.packed_fp4,
        SOFTWARE_FP8=software_fp8,
        CHUNK_TOKENS=_CHUNK,
        STATS=bool(use_stats),
        STAGED_CACHE=_CACHE if cache is None else cache,
        num_warps=8 if block_r == 128 else 4,
    )


# ---------------------------------------------------------------------------------------------------------------------
# CPU gather (worker thread).


def _u64(a):
    """View 2-D byte rows as uint64 words when 8-byte aligned and contiguous."""
    import numpy as np

    if a.ndim == 2 and a.shape[1] % 8 == 0 and a.flags.c_contiguous and a.ctypes.data % 8 == 0:
        return a.view(np.uint64)
    return a


def _build_gather(backend, threads):
    """(gather, touch, name). gather(hashes, vs, ve, w, s, out_v, out_s, out_ids, r0, r1) copies table rows
    hashes[r] - vs of w / s into row r of out_v / out_s for r in [r0, r1) and stores the hash in out_ids[r] (-1
    when outside [vs, ve)); touch(buf, stride) reads one byte every `stride` bytes (page pre-fault)."""
    import numpy as np

    if backend == "numba":
        try:
            import numba

            @numba.njit(nogil=True, parallel=True, cache=False)
            def gather(hashes, vs, ve, w, s, out_v, out_s, out_ids, r0, r1):
                nw = w.shape[1]
                ns = s.shape[1]
                for r in numba.prange(r0, r1):
                    h = np.int64(hashes[r])
                    if h >= vs and h < ve:
                        loc = h - vs
                        for k in range(nw):
                            out_v[r, k] = w[loc, k]
                        for k in range(ns):
                            out_s[r, k] = s[loc, k]
                        out_ids[r] = hashes[r]
                    else:
                        out_ids[r] = -1

            @numba.njit(nogil=True, parallel=True, cache=False)
            def touch(buf, stride):
                n = buf.shape[0] // stride
                acc = 0
                for i in numba.prange(n):
                    acc += buf[i * stride]
                return acc

            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            return gather, touch, f"numba x{numba.get_num_threads()}"
        except Exception as e:  # noqa: BLE001
            _log_once("numba", f"pid {os.getpid()}: Numba unavailable ({e!r}); numpy.take on {threads} threads")
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(threads, thread_name_prefix="vpd-engram-np")

    def gather(hashes, vs, ve, w, s, out_v, out_s, out_ids, r0, r1):
        step = max(1, -(-(r1 - r0) // threads))

        def part(a):
            b = min(r1, a + step)
            h = hashes[a:b].astype(np.int64)
            ok = (h >= vs) & (h < ve)
            loc = np.where(ok, h - vs, 0)
            np.take(w, loc, axis=0, out=out_v[a:b])
            np.take(s, loc, axis=0, out=out_s[a:b])
            out_ids[a:b] = np.where(ok, hashes[a:b], -1)

        list(pool.map(part, range(r0, r1, step)))

    def touch(buf, stride):
        return int(buf[::stride].sum(dtype=np.uint64))

    return gather, touch, f"numpy x{threads}"


def _numa_cpus(device_index):
    """(node, CPUs of the GPU's NUMA node within this process's affinity) or (None, None)."""
    try:
        from vllm.platforms import current_platform

        node = current_platform.get_all_device_numa_nodes()[device_index]
        cpus = set()
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            for part in f.read().strip().split(","):
                lo, _, hi = part.partition("-")
                cpus.update(range(int(lo), int(hi or lo) + 1))
        cpus &= os.sched_getaffinity(0)
        return (node, cpus) if cpus else (node, None)
    except Exception:  # noqa: BLE001
        return None, None


def _cpulist(cpus):
    cpus = sorted(cpus)
    out, start = [], None
    for i, c in enumerate(cpus):
        if start is None:
            start = c
        if i + 1 == len(cpus) or cpus[i + 1] != c + 1:
            out.append(f"{start}-{c}" if c != start else f"{c}")
            start = None
    return ",".join(out)


def _host_region(nbytes):
    """(cpu uint8 view, transfer view, kind): HIP VMM host memory (the transfer view is its GPU mapping) or pinned."""
    import torch

    if _HOST == "vmm":
        try:
            from vllm.models.deepseek_v41.amd.ops import engram_host_table as eht

            handles, fds, padded = eht._create_table(nbytes)
            try:
                cpu, gpu = eht._map_table(eht.ExportedHostTable(padded, ""), nbytes, fds, handles)
            finally:
                # The mappings keep the allocations alive (as share_host_table does).
                eht._close(fds)
                eht._release(handles)
            cpu.zero_()
            return cpu, gpu, "vmm"
        except Exception as e:  # noqa: BLE001
            _log_once("vmm", f"pid {os.getpid()}: HIP VMM host staging unavailable ({e!r}); using pinned memory")
    t = torch.zeros(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
    return t, t, "pinned"


# ---------------------------------------------------------------------------------------------------------------------
# Manager: staging, worker thread, per-step plan.


class _Slot:
    def __init__(self, i):
        self.i = i
        self.token = 0
        self.inflight = 0
        self.consumed = {}  # layer idx -> Event recorded after each lookup reading this slot in its step
        self.uploaded = {}  # layer idx -> stable Event, the last upload's fence
        self.published = {}  # layer idx -> token of the last complete upload


class _Step:
    def __init__(self, T):
        self.T = T
        self.seen = set()
        self.skip = None
        self.slot = None
        self.token = 0
        self.prev = {}


class _Layer:
    """One registered Engram layer: its staging in both slots and the CPU views of its table."""

    def __init__(self, layer, emb, cap):
        import weakref

        import numpy as np
        import torch

        self.ref = weakref.ref(layer)
        self.emb = emb
        self.idx = int(layer.layer_hash_index)
        self.early = self.idx < _EARLY
        self.cols = emb.part_n_hash_cols
        self.cap = cap
        self.R = cap * self.cols
        self.rb = emb.row_bytes
        self.sb = emb.dim // emb.block_size
        self.vs, self.ve = int(emb.vocab_start_idx), int(emb.vocab_end_idx)
        self.tkey = None
        w, s = self.table_np()
        R, rb, sb = self.R, self.rb, self.sb

        def up(n):
            return -(-n // _ALIGN) * _ALIGN

        parts = [("val", R * rb), ("scl", R * sb), ("ids", R * 4), ("hash", R * 4)]
        per_slot = sum(up(n) for _, n in parts)
        cpu, xfer, self.host_kind = _host_region(2 * per_slot + _ALIGN)
        cnp = cpu.numpy()
        self.host_bytes = 2 * per_slot + _ALIGN
        self.host = []
        off = 0
        for _ in range(2):
            h = {}
            for name, n in parts:
                h[name + "_x"] = xfer[off : off + n]
                h[name + "_np"] = cnp[off : off + n]
                off += up(n)
            # numpy views with the table views' dtypes (the gather is compiled for them).
            h["val"] = h["val_np"].reshape(R, rb).view(w.dtype)
            h["scl"] = h["scl_np"].reshape(R, sb).view(s.dtype)
            h["ids"] = h["ids_np"].view(np.int32)
            h["hash"] = h["hash_np"].view(np.int32)
            h["val_x"] = h["val_x"].view(R, rb)
            h["scl_x"] = h["scl_x"].view(R, sb)
            h["ids_x"] = h["ids_x"].view(torch.int32)
            h["hash_x"] = h["hash_x"].view(torch.int32)
            self.host.append(h)
        self.h_stats_x = xfer[off : off + 16].view(torch.int64)
        self.h_stats = cnp[off : off + 16].view(np.int64)
        device = layer.staged_rows.device
        n_chunks = -(-cap // _CHUNK)
        self.dev = []
        for _ in range(2):
            self.dev.append(
                {
                    "val": torch.empty(R, rb, dtype=torch.uint8, device=device),
                    "scl": torch.empty(R, sb, dtype=torch.uint8, device=device),
                    "ids": torch.full((R,), -1, dtype=torch.int32, device=device),
                    "ready": torch.full((n_chunks,), -1, dtype=torch.int64, device=device),
                }
            )
        self.dev_bytes = 2 * (R * (rb + sb + 4) + 8 * n_chunks)
        self.d_stats = torch.zeros(2, dtype=torch.int64, device=device)

    def table_np(self):
        """uint64 (or uint8) numpy views of the host table's values and scales, re-derived if the storage moved."""
        w = self.emb.weight.data
        s = self.emb.weight_scale_inv.data
        key = (w.data_ptr(), s.data_ptr(), tuple(w.shape), tuple(s.shape))
        if key != self.tkey:
            import torch

            if w.device.type != "cpu" or s.device.type != "cpu" or not (w.is_contiguous() and s.is_contiguous()):
                raise RuntimeError("Engram table is not a contiguous CPU tensor")
            self.tw = _u64(w.view(torch.uint8).numpy())
            self.ts = _u64(s.view(torch.uint8).numpy())
            if self.tkey is not None and (self.tw.dtype, self.ts.dtype) != (self.host[0]["val"].dtype,
                                                                           self.host[0]["scl"].dtype):
                raise RuntimeError("Engram table views changed dtype after registration")
            self.tkey = key
        return self.tw, self.ts


class _Manager:
    def __init__(self, device):
        import collections
        import queue

        import torch

        self.device = device
        self.layers = {}
        self.slots = [_Slot(0), _Slot(1)]
        self.next = 0
        self.token = 0
        self.step = None
        self.cap = None
        self.broken = None
        self.lock = threading.Lock()
        self.q = queue.Queue()
        self.hold = threading.Event()  # test hook: pauses the worker between chunks
        self.n = collections.Counter()  # step outcomes (main thread)
        self.w = collections.Counter()  # worker counters
        self.snap_ev = None
        self.use_stats = _STATS
        self.stats_dummy = torch.zeros(2, dtype=torch.int64, device=device)
        self.up = torch.cuda.Stream(device=device)
        self.d2h = torch.cuda.Stream(device=device)
        self.started = threading.Event()
        self.info = ""
        self.gather = self.touch = None
        self.thread = threading.Thread(target=self._run, name="vpd-engram-prefetch", daemon=True)
        self.thread.start()
        if not self.started.wait(600):
            self.fail("worker did not start in 600 s")
        import atexit

        atexit.register(self.close)

    # -- worker thread
    def _run(self):
        import torch

        kind = None
        try:
            torch.cuda.set_device(self.device)
            node, cpus = _numa_cpus(self.device.index or 0) if _NUMA else (None, None)
            where = ""
            if cpus:
                os.sched_setaffinity(0, cpus)  # this thread; the gather threads inherit it
                where = f" on NUMA node {node} (CPUs {_cpulist(cpus)})"
            self.gather, self.touch, name = _build_gather(_BACKEND, _THREADS)
            self.info = f"{name}{where}"
        except BaseException as e:  # noqa: BLE001
            self.fail(f"worker init: {e!r}")
        self.started.set()
        while True:
            task = self.q.get()
            kind = task[0] if task is not None else None
            try:
                if task is None:
                    return
                if kind == "step":
                    self._do_step(*task[1:])
                elif kind in ("warm", "touch"):
                    self._do_prep(*task)
                elif kind == "call":
                    task[1]()
            except BaseException as e:  # noqa: BLE001
                if kind == "warm":
                    task[2]["error"] = repr(e)
                else:
                    self.fail(f"worker {kind}: {e!r}")
            finally:
                if kind == "warm":
                    task[2]["done"].set()
                if kind == "step":
                    with self.lock:
                        task[2].inflight -= 1
                self.q.task_done()

    def _do_prep(self, kind, lay, box=None):
        import numpy as np

        if self.broken or self.gather is None:
            raise RuntimeError(f"worker unavailable ({self.broken})")
        w, s = lay.table_np()
        if kind == "warm":
            # Compile the gather for this layer's dtypes on tiny arrays (Numba holds the GIL while compiling).
            t0 = time.perf_counter()
            h = np.zeros(1, np.int32)
            ov = np.zeros((1, w.shape[1]), w.dtype)
            os_ = np.zeros((1, s.shape[1]), s.dtype)
            oid = np.zeros(1, np.int32)
            self.gather(h, 0, 1, w[:1], s[:1], ov, os_, oid, 0, 1)
            self.touch(np.zeros(8192, np.uint8), 4096)
            box["compile_s"] = time.perf_counter() - t0
        else:
            # Fault in this process's CPU mapping of the table (TTM maps it lazily, 4 KiB PTEs).
            t0 = time.perf_counter()
            for a in (w, s):
                self.touch(a.reshape(-1).view(np.uint8), 4096)
            self.w["prefault_ms"] += int(1000 * (time.perf_counter() - t0))
            self.w["prefault_layers"] += 1

    def _do_step(self, lay, slot, token, T, ev, prev):
        import torch

        t0 = time.perf_counter()
        ev.synchronize()  # the hashes are on the host
        t1 = time.perf_counter()
        if self.broken or slot.token != token:
            self.w["stale"] += 1
            return
        up_ev = slot.uploaded.get(lay.idx)
        if up_ev is not None:
            up_ev.synchronize()  # the previous upload from this host staging has finished
        t2 = time.perf_counter()
        w, s = lay.table_np()
        h, d = lay.host[slot.i], lay.dev[slot.i]
        cols = lay.cols
        with torch.cuda.stream(self.up):
            if prev is not None:
                self.up.wait_event(prev)  # lookups of this slot's previous step have read the device staging
            for c0 in range(0, T, _CHUNK):
                while self.hold.is_set():
                    time.sleep(0.0005)
                if self.broken:
                    raise RuntimeError(f"stopped ({self.broken})")
                c1 = min(T, c0 + _CHUNK)
                r0, r1 = c0 * cols, c1 * cols
                self.gather(h["hash"], lay.vs, lay.ve, w, s, h["val"], h["scl"], h["ids"], r0, r1)
                d["val"][r0:r1].copy_(h["val_x"][r0:r1], non_blocking=True)
                d["scl"][r0:r1].copy_(h["scl_x"][r0:r1], non_blocking=True)
                d["ids"][r0:r1].copy_(h["ids_x"][r0:r1], non_blocking=True)
                # In stream order after the chunk's copies: a lookup that reads this marker sees the rows.
                d["ready"][c0 // _CHUNK].fill_(token)
            if up_ev is None:
                up_ev = slot.uploaded[lay.idx] = torch.cuda.Event()
            up_ev.record(self.up)
        slot.published[lay.idx] = token
        t3 = time.perf_counter()
        self.w["layer_steps"] += 1
        self.w["rows"] += T * cols
        self.w["hash_wait_us"] += int(1e6 * (t1 - t0))
        self.w["slot_wait_us"] += int(1e6 * (t2 - t1))
        self.w["work_us"] += int(1e6 * (t3 - t2))

    def fail(self, msg):
        if self.broken is None:
            self.broken = msg
            _log(f"pid {os.getpid()}: prefetch off for the rest of the process: {msg}")

    def close(self):
        """Stop the worker (atexit; tests)."""
        if self.thread.is_alive():
            if self.broken is None:
                self.broken = "closed"
            self.hold.clear()
            self.q.put(None)
            self.thread.join(timeout=5)

    def drain(self):
        """Test hook: wait until the worker is idle and its copies have landed."""
        self.q.join()
        self.up.synchronize()

    # -- registration (main thread, Engram.__init__)
    def register(self, layer, emb, cap):
        if self.broken:
            return f"prefetch off ({self.broken})"
        idx = int(layer.layer_hash_index)
        if idx in self.layers:
            old = self.layers[idx].ref()
            if old is not None and old is not layer:
                return f"layer_hash_index {idx} already registered"
        lay = _Layer(layer, emb, cap)
        box = {"done": threading.Event()}
        self.q.put(("warm", lay, box))
        if not box["done"].wait(600):
            return "gather compile timed out"
        if "error" in box:
            return f"gather compile failed: {box['error']}"
        self.layers[idx] = lay
        self.cap = cap if self.cap is None else min(self.cap, cap)
        layer._vpd_pf_lay = lay
        layer._vpd_use = None
        if _PREFAULT:
            self.q.put(("touch", lay))
        _log(
            f"pid {os.getpid()}: Engram layer {idx} registered: {'early (side stream at forward start)' if lay.early else 'at use (inline)'}"
            f" schedule, table {emb.weight.shape[0]} rows x {lay.rb} B + {lay.sb} B, 2 slots x {cap} tokens, "
            f"GPU {lay.dev_bytes / 2**20:.1f} MiB, host {lay.host_bytes / 2**20:.1f} MiB ({lay.host_kind}); "
            f"worker {self.info}, gather compile {box.get('compile_s', 0):.1f} s, chunk {_CHUNK} tokens, "
            f"prefault {'queued' if _PREFAULT else 'off'}"
        )
        return None

    # -- per step (main thread)
    def _begin(self, T):
        import torch

        for lay in self.layers.values():
            layer = lay.ref()
            if layer is not None:
                layer._vpd_use = None
        st = _Step(T)
        if self.broken:
            st.skip = "off"
        elif T < _MIN:
            st.skip = "small"
        elif self.cap is None or T > self.cap:
            st.skip = "big"
        elif torch.cuda.is_current_stream_capturing():
            st.skip = "capture"
        else:
            slot = self.slots[self.next]
            with self.lock:
                busy = slot.inflight > 0
            if busy:
                st.skip = "busy"
            else:
                self.next ^= 1
                self.token += 1
                slot.token = self.token
                st.prev, slot.consumed = slot.consumed, {}
                st.slot, st.token = slot, self.token
        self.n["steps"] += 1
        self.n[st.skip or "prefetched"] += 1
        self.step = st
        if st.skip is None and self.n["prefetched"] <= 2 or self.n["steps"] % _LOG_EVERY == 0:
            self.report()
        return st

    def plan(self, layer, hash_ids):
        """(slot, token) when this layer's lookup takes the prefetch path this step, else None."""
        import torch

        lay = layer._vpd_pf_lay
        T = hash_ids.shape[0]
        st = self.step
        if st is None or lay.idx in st.seen or T != st.T:
            st = self._begin(T)
        st.seen.add(lay.idx)
        if st.skip is not None:
            return None
        if (
            hash_ids.dtype != torch.int32
            or hash_ids.dim() != 2
            or hash_ids.shape[1] != lay.cols
            or hash_ids.device != self.device
            or T > lay.cap
        ):
            self.n["mismatch"] += 1
            _log_once("mismatch", f"pid {os.getpid()}: hash ids {tuple(hash_ids.shape)} {hash_ids.dtype} "
                                  f"{hash_ids.device} do not match layer {lay.idx}; image path")
            return None
        slot, R = st.slot, T * lay.cols
        h = lay.host[slot.i]
        cur = torch.cuda.current_stream(self.device)
        self.d2h.wait_stream(cur)
        with torch.cuda.stream(self.d2h):
            h["hash_x"][:R].view(T, lay.cols).copy_(hash_ids, non_blocking=True)
            ev = torch.cuda.Event(blocking=True)
            ev.record(self.d2h)
        hash_ids.record_stream(self.d2h)
        slot.consumed[lay.idx] = torch.cuda.Event()
        with self.lock:
            slot.inflight += 1
        self.q.put(("step", lay, slot, st.token, T, ev, st.prev.get(lay.idx)))
        return slot, st.token

    def lookup(self, lay, hash_ids, out, slot, token, background):
        """Launch the prefetch-aware lookup on the current stream; False if it could not be launched."""
        if self.broken and self.broken.startswith("kernel"):
            return False
        stats = lay.d_stats if self.use_stats else self.stats_dummy
        try:
            _launch(lay.emb, hash_ids, out, lay.dev[slot.i], token, background, stats, self.use_stats)
            return True
        except Exception as e:  # noqa: BLE001
            if self.use_stats:
                self.use_stats = False
                _log(f"pid {os.getpid()}: prefetch lookup kernel failed with hit counters ({e!r}); retrying without")
                try:
                    _launch(lay.emb, hash_ids, out, lay.dev[slot.i], token, background, self.stats_dummy, False)
                    return True
                except Exception as e2:  # noqa: BLE001
                    e = e2
            self.fail(f"kernel: {e!r}")
            return False

    def report(self):
        """Counter line; kernel hit counters come from the previous snapshot (copied without a sync)."""
        import torch

        prev = None
        if self.snap_ev is not None and self.snap_ev.query():
            prev = {i: (int(l.h_stats[0]), int(l.h_stats[1])) for i, l in sorted(self.layers.items())}
        if self.use_stats and self.layers:
            cur = torch.cuda.current_stream(self.device)
            for lay in self.layers.values():
                lay.h_stats_x.copy_(lay.d_stats, non_blocking=True)
            self.snap_ev = torch.cuda.Event()
            self.snap_ev.record(cur)
        n, w = self.n, self.w
        ls = max(1, w["layer_steps"])
        skips = ", ".join(f"{k} {n[k]}" for k in ("small", "busy", "big", "capture", "mismatch", "off") if n[k])
        if prev is None:
            kern = "n/a yet" if self.use_stats else "off"
        else:
            kern = ", ".join(
                f"L{i} {100.0 * a / max(1, a + b):.1f}% staged of {(a + b) / 1e6:.1f}M" for i, (a, b) in prev.items()
            )
        _log(
            f"pid {os.getpid()}: steps {n['steps']} (prefetched {n['prefetched']}{', ' + skips if skips else ''}); "
            f"worker {w['layer_steps']} layer-steps, {w['rows'] / 1e6:.1f}M rows staged, per layer-step: hash wait "
            f"{w['hash_wait_us'] / 1e3 / ls:.2f} ms, slot wait {w['slot_wait_us'] / 1e3 / ls:.2f} ms, gather+upload "
            f"{w['work_us'] / 1e3 / ls:.2f} ms, stale {w['stale']}; prefault {w['prefault_layers']} layers "
            f"{w['prefault_ms'] / 1e3:.1f} s; kernel rows: {kern}; at-use fallbacks {n['use_fallback']}; "
            f"{'OFF: ' + self.broken if self.broken else 'ok'}"
        )


def _register(m, layer, max_tokens, head_dim):
    """None if `layer` now takes the prefetch path, else why not."""
    global _MGR
    import torch

    rows = getattr(layer, "staged_rows", None)
    emb = getattr(layer, "embed_tokens", None)
    if rows is None or emb is None or rows.device.type != "cuda":
        return f"staging on {getattr(rows, 'device', None)}"
    checks = (
        (getattr(emb, "cpu_offload", False), "table not CPU-offloaded"),
        (getattr(emb, "dp_size", 0) == 1 and getattr(emb, "tp_size", 0) == 1, "TP/DP-sharded table"),
        (not getattr(emb, "peer_rows", 0) and getattr(emb, "_peer_group", None) is None, "peer table"),
        (emb.head_start == 0 and emb.part_n_hash_cols == emb.n_hash_cols, "head-sharded table"),
        (not emb._uses_small_host_pages, "small-page (/dev/shm) table: the image sorts its lookups"),
        (getattr(layer, "_batch", None) is None, "EngramBatch layer"),
        (getattr(layer, "_prefetch_stream", None) is not None, "no side stream"),
        (getattr(layer, "use_sequence_parallel", False) is False, "sequence parallel"),
        (rows.dtype == torch.bfloat16 and rows.shape[0] == max_tokens and rows.shape[1] == emb.part_n_hash_cols
         and rows.shape[2] == emb.dim == head_dim, f"staging {tuple(rows.shape)} {rows.dtype}"),
        (emb.dim % emb.block_size == 0 and emb.row_bytes == (emb.dim // 2 if emb.packed_fp4 else emb.dim),
         "row layout"),
        (0 <= int(layer.layer_hash_index) < _MAX_LAYERS, "layer index"),
        (emb.weight.device.type == "cpu" and emb.weight_scale_inv.device.type == "cpu", "table not on the CPU"),
    )
    for ok, why in checks:
        if not ok:
            return why
    if _MGR is None:
        _MGR = _Manager(rows.device)
    elif _MGR.device != rows.device:
        return f"second device {rows.device}"
    return _MGR.register(layer, emb, max_tokens)


def _patch(m):
    import functools

    import torch

    global _M
    blob = _blob(m.__file__)
    if blob != _BASE_BLOB:
        msg = f"{m.__file__} is blob {blob[:10]}, not the 9c1d45c2 snapshot's {_BASE_BLOB[:10]}"
        if not _ANY_BASE:
            _log(f"NOT patched in pid {os.getpid()}: {msg} (VPD_P_ENGRAM_PREFETCH_ANY_BASE=1 to patch anyway)")
            return
        _log(f"pid {os.getpid()}: {msg}; patching anyway (VPD_P_ENGRAM_PREFETCH_ANY_BASE=1)")
    E = m.Engram
    for name in ("_init_staging", "prepare_embeddings", "_ready_rows", "_start_prefetch"):
        if not callable(getattr(E, name, None)):
            _log(f"NOT patched in pid {os.getpid()}: Engram.{name} missing")
            return
    _M = m
    orig_init = E._init_staging
    orig_prepare = E.prepare_embeddings
    orig_ready = E._ready_rows

    @functools.wraps(orig_init)
    def _init_staging(self, max_tokens, head_dim):
        orig_init(self, max_tokens, head_dim)
        if not _ON:
            return
        try:
            why = _register(m, self, max_tokens, head_dim)
        except Exception as e:  # noqa: BLE001
            why = f"registration failed: {e!r}"
        if why:
            idx = getattr(self, "layer_hash_index", "?")
            _log_once(f"reg{idx}:{why}", f"pid {os.getpid()}: Engram layer {idx} keeps the image's lookup ({why})")

    @functools.wraps(orig_prepare)
    def prepare_embeddings(self, hash_ids):
        mgr = _MGR
        lay = self.__dict__.get("_vpd_pf_lay")
        if mgr is None or lay is None:
            return orig_prepare(self, hash_ids)
        try:
            plan = mgr.plan(self, hash_ids)
        except Exception as e:  # noqa: BLE001
            mgr.fail(f"plan: {e!r}")
            plan = None
        if plan is None:
            return orig_prepare(self, hash_ids)
        slot, token = plan
        rows = self.staged_rows[: hash_ids.shape[0]]
        assert rows.shape[0] == hash_ids.shape[0], "engram staging buffer too small"
        if not lay.early:
            # Looked up in _ready_rows, after the preceding decoder layers gave the worker time to stage the rows.
            self._vpd_use = (hash_ids, slot, token)
            return None
        # The image's _start_prefetch (ROCm: always the side stream), with the prefetch-aware kernel.
        current = stream = torch.cuda.current_stream()
        _, inline_min_tokens = m._engram_lookup_thresholds(hash_ids.device)  # ROCm: None (never inline)
        num_tokens = hash_ids.shape[0]
        if inline_min_tokens is not None and m.is_forward_context_available():
            # All DP ranks must agree, or EP collectives wait on the slowest one.
            if dp := m.get_forward_context().dp_metadata:
                num_tokens = int(dp.num_tokens_across_dp_cpu.max())
        if inline_min_tokens is not None and num_tokens >= inline_min_tokens:
            if not mgr.lookup(lay, hash_ids, rows, slot, token, background=False):
                self.embed_tokens.lookup(hash_ids, rows)
        else:
            stream = self._prefetch_stream
            stream.wait_stream(current)
            hash_ids.record_stream(stream)
            with torch.cuda.stream(stream):
                if not mgr.lookup(lay, hash_ids, rows, slot, token, background=True):
                    self.embed_tokens.lookup(hash_ids, rows, background=True)
        self._prefetch_done.record(stream)
        slot.consumed[lay.idx].record(stream)
        return None

    @functools.wraps(orig_ready)
    def _ready_rows(self, num_tokens):
        pend = self.__dict__.get("_vpd_use")
        if pend is None:
            return orig_ready(self, num_tokens)
        self._vpd_use = None
        hash_ids, slot, token = pend
        lay = self._vpd_pf_lay
        rows = self.staged_rows[: hash_ids.shape[0]]
        mgr = _MGR
        ok = (
            mgr is not None
            and mgr.step is not None
            and mgr.step.token == token
            and mgr.lookup(lay, hash_ids, rows, slot, token, background=False)
        )
        if not ok:
            if mgr is not None:
                mgr.n["use_fallback"] += 1
            self.embed_tokens.lookup(hash_ids, rows)  # the image's lookup, inline
        slot.consumed[lay.idx].record(torch.cuda.current_stream())
        return self.staged_rows[:num_tokens]

    for fn, orig in ((_init_staging, orig_init), (prepare_embeddings, orig_prepare), (_ready_rows, orig_ready)):
        fn._vpd_orig = orig
    E._init_staging = _init_staging
    E.prepare_embeddings = prepare_embeddings
    E._ready_rows = _ready_rows
    _log(
        f"patched {_TARGET}.Engram._init_staging + prepare_embeddings + _ready_rows in pid {os.getpid()} (threads "
        f"{_THREADS}, backend {_BACKEND}, steps >= {_MIN} tokens, early layers < {_EARLY}, chunk {_CHUNK} tokens, "
        f"host staging {_HOST}, staged loads '{_CACHE or 'plain'}', hit counters {_STATS}, prefault {_PREFAULT})"
    )


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET or getattr(_find_guard, "on", False):
                return None
            _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
            try:
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
            finally:
                _find_guard.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
