# T07 — LD_PRELOAD shim timing Mooncake HIP transport batches (diagnostic, not a lever)

What: a new C file (hipxfer_trace.c) that interposes hipMemcpyAsync (kind hipMemcpyDefault, size >= 64 KiB),
hipEventRecord and hipEventSynchronize, adds its own GPU events around each copy, and writes one line per batch:
`ts_ns tid dev n bytes wall_us enq_us gap_us sync_us gpu_span_us gpu_sum_us gpu_max_us streams`.

Why: to locate where a slow Mooncake call spends its time (host enqueue, gaps, sync wait, or the copies' GPU span)
without rebuilding Mooncake. On GLM-5.2 same-node (clean batches > 1 GB) wall/GPU-span median was 1.00 and the
per-copy GPU rate 4.89 GiB/s: the time is spent while the copies execute on the GPU.

How: build with hipcc -shared -fPIC, LD_PRELOAD it into the prefill container with HIPXFER_DIR set. Caveat: it times
at most MAXC = 1024 copies per batch (later copies are counted in bytes but not in the GPU span, line tagged
OVERFLOW) and caps streams at MAXS = 16; raise both before use and exclude OVERFLOW lines from any rate. The run
with the shim scored inside the baseline noise band (n = 1).
