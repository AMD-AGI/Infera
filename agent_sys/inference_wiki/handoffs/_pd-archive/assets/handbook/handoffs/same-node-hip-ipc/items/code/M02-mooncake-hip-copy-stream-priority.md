# M02 — high-priority Mooncake HIP copy streams (MC_HIP_STREAM_PRIORITY=default|high)

What: `stream_pool.cpp` only. With MC_HIP_STREAM_PRIORITY=high the copy streams are created with
hipStreamCreateWithPriority(..., hipStreamNonBlocking, greatest_priority); unset/default = upstream behaviour.
Submitted upstream as draft Mooncake PR #5005 (HIP build + 4/4 CTest cases pass; no serving-speedup claim).

Why: ROCm 7.2.0 CLR maps all streams of a process onto GPU_MAX_HW_QUEUES (default 4) normal-priority AQL queues and
every packet carries the barrier bit, so a peer-copy stream's packets can queue behind long compute kernels on the
same HW queue (code read). Microbench (GPU0 -> GPU4, 75 x 9 MiB, 200 ms full-GPU kernel on the source GPU):
normal 64 streams 200.6 ms; high-priority 64 streams 11.0 ms (59.7 GiB/s); byte-exact.

How: build Mooncake with this patch, set MC_HIP_STREAM_PRIORITY=high on the sending leg (prefill), confirm the
'StreamPool: ... priority high' log line, then A/B end to end. Status: image built, NEVER run end to end; the
production effect is unknown. Env-only alternative: GPU_MAX_HW_QUEUES=16 (or 40) + MC_HIP_NUM_STREAMS=8
(13.4 / 12.3 ms in the same microbench).
