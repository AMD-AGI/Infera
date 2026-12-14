# 0001 runshare v2: decode in-flight KV cap (rejected lever, kept for reference)

What: a patch to SGLang `python/sglang/srt/disaggregation/decode.py` (v0.5.21-era build
`0.5.21.dev20261008+g11b1fb21de`, base file md5 bd1e5fe7...) that, in `DecodePreallocQueue.pop_preallocated`, admits a
prealloc request onto a decode DP rank only if

    (pool used - sum of running requests' kv_allocated_len) + required_alloc_tokens < (1 - SHARE) * pool

so running requests always keep >= SHARE of the pool. A non-fitting request is skipped (smaller requests behind it may
enter) until the oldest blocked request has waited longer than `LOCAL_RUNSHARE_MAX_WAIT_S` (default 5 s); then the scan
stops (stock FIFO break, anti-starvation). Rebootstrap requests are exempt; a request may always enter when nothing is
in the transfer or waiting queue. Every 100th block per rank logs `LOCAL-RUNSHARE block #n: nonrunning= cand= cap=
running= pool= xfer= waiting= waited= skip|stop`.

v1 (not shipped here) is the same patch with `break` instead of skip (no wait timer); it regressed C40 warm by 3.8 %.

Gate: `LOCAL_DECODE_RUNNING_KV_SHARE` (0 / unset = off = stock behaviour; 0.5 used). The env and log names were
renamed to a neutral `LOCAL_` prefix for this handoff (the original used a personal prefix); the logic is unchanged.

Why: a project-owner rule (2026-10-12) to stop in-flight (prealloc -> transfer) requests from hogging decode KV under the
`early` allocation policy. No v0.5.21 flag expresses a running/in-flight share.

How it was applied: as a read-only runtime file overlay of the patched `decode.py` on the decode container only (no
image rebuild), plus the env vars on the decode leg. Verify engagement with the log tag and with decode
`pre-allocated usage` max <= SHARE (+ page slack) under a burst that must reach the cap.

Result: functional (cap held at 0.42-0.50 under a 64 x ~231k-token burst, 0 faults), but no throughput gain:
C56 A2 17,611 vs 18,016 no patch (-2.2 %), C64 A3 15,070 vs 15,108 (-0.3 %), single runs. Not upstreamed.

Porting note: line numbers drift between SGLang versions; the hook points are the start of `pop_preallocated` (after
the budget is computed) and the per-request loop right after the KV budget check, plus the bookkeeping right after
`_pre_alloc`.
