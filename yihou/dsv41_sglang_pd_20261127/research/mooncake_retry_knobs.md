# Mooncake RDMA retry/timeout knobs (code read, 2026-11-28 21:20Z)

Source: local Mooncake checkout `/home/yihou/dev/git.16-19/Mooncake` @ 1903dc7a (2026-11-13). NOT yet confirmed to match the
Mooncake build inside lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 - check the image's version before relying on this.

Context: finding xnode-rdma-transport-retry-exceeded-20261128 (C p3 -> B d0 over ionic_2, "transport retry counter exceeded",
i.e. IBV_WC_RETRY_EXC_ERR).

| layer | knob | value | where |
|---|---|---|---|
| QP HW ACK timeout | attr.timeout | 14 (4.096 us * 2^14 ~ 67 ms per attempt), hard-coded | rdma_endpoint.cpp:43 kTimeout, :536 |
| QP HW retry count | attr.retry_cnt | 7 (kRetryCount, :1691) / 3 (:537, other setup path), hard-coded | rdma_endpoint.cpp |
| QP RNR retry | attr.rnr_retry | 7 (infinite) | rdma_endpoint.cpp:538, :1692 |
| SW slice re-post | MC_RETRY_CNT | default 9 (config.h:75); failed slice re-posted, rotating context (worker_pool.cpp:1927) | config.cpp:331 |
| RoCE traffic class | MC_IB_TC | default unset -> 0 | config.cpp:791, rdma_endpoint.cpp:519/1639 |
| service level | MC_IB_SL | default unset -> 0 | config.cpp:~810 |
| slice timeout | MC_SLICE_TIMEOUT | see config.cpp:462 | |

Observations only (no conclusion):
- The HW retry/timeout are not env-tunable in this checkout; RETRY_EXC_ERR means ~7 x 67 ms with no ACK on that QP.
- Traffic class is 0 unless MC_IB_TC is set. Whether the crusoe fabric expects a specific DSCP/TC for lossless RoCE is
  unknown; no MC_IB_TC/NCCL_IB_TC setting was found in our scripts, the skills, or llying's repro kit.
- Next measurement: per-NIC error/drop counters on ionic_2 (B and C) before/after a run, and whether retries correlate with
  load; ask the pool/infra which TC (if any) is lossless on rail fc01:500.

## ionic_2 hw_counters snapshot (cumulative since node boot, incl. other users; mid s6-p16d8 c1536, ~21:21Z)
Files: /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s6-p16d8/nic_<host>_<HHMM>.txt. Non-zero error-type counters:

| counter | v3-136 (B) | v3-027 (C) |
|---|---|---|
| req_tx_retry_excd_err | 18 | 11 |
| tx_rdma_ack_timeout | 64,568 | 56,916 |
| req_rx_pkt_seq_err | 102,659 | 127,181 |
| resp_rx_outouf_seq | 2,725,667 | 2,247,614 |
| resp_tx_pkt_seq_err | 1,179,319 | 1,050,776 |
| rx_rdma_ecn_pkts | 704,636,289 | 480,570,633 |
| rx_rdma_cnp_pkts | 82,507,669 | 109,192,474 |
| tx_rdma_cnp_pkts | 289,729,414 | 221,117,973 |

Cumulative, so no attribution yet; a second snapshot at run end gives the per-run delta.

## Image check (21:27Z)
lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 ships Mooncake vendored at /opt/venv/lib/python3.12/site-packages/mooncake
(no dist-info, version/commit not found). Its .so contains the MC_IB_TC and MC_IB_SL env strings, so both knobs exist in the image.
Whether its HW timeout/retry constants equal the 14/7 read above is not verified (constants are not visible via strings).

## s6-p16d8 occurrences
- 21:34:52Z A p0 (v3-219) -> peer 10.245.155.20 = v3-027 (C, d1) @ionic_2: "transport retry counter exceeded", slice 64 KiB
  (opcode 1 = write), retry_cnt 0 of max 9 (SW re-post follows). Single line, no CQ-poll flood, client errors 0 at that time.
  Round 4's burst was C -> B; this one is A -> C, so the pairs differ.

## s6-p16d8 c1536 live queue sample (21:46:23Z, single sample, sums over the 4 DP ranks per engine)
| engine | waiting (num_queue_reqs) | prefill inflight (KV sending) | running | decode transfer queue | token_usage (sum of 4) | gen tok/s |
|---|---|---|---|---|---|---|
| p0 A | 81 | 7 | 8 | - | 0.08 | - |
| p1 A | 76 | 16 | 11 | - | 0.08 | - |
| p2 B | 79 | 9 | 9 | - | 0.08 | - |
| p3 C | 57 | 14 | 14 | - | 0.08 | - |
| d0 B | 0 | - | 509 | 198 | 1.75 | 24,599 |
| d1 C | 0 | - | 465 | 193 | 1.63 | 21,782 |
Single sample: ~293 requests waiting at P and ~391 in D transfer queues. No conclusion; the gauges.txt time series
(if collected for this run) is needed for a time-split.

## Why one transport failure becomes a burst (code read in the running image, 22:25Z) [first-hand]
sglang `srt/disaggregation/mooncake/conn.py` (image v0.5.23-rocm10-mi35x-20261111):
- :3026-3031: if `send_kvcache_slice` returns != 0 once, `session_failures[sid] >= 1` -> `failed_sessions.add(sid)` ("if the session
  fails once, mark it as failed"), and that request fails ("Failed to send kv chunk ...").
- :2855-2878: every later chunk whose decode session is in `failed_sessions` fails at once with "Decode instance could be dead, remote
  mooncake session <sid> is not alive".
- :3449-3497: a probe loop (`SGLANG_ENABLE_FAILED_SESSION_PROBE`=True) probes blacklisted sessions; `send_probe` rc 0 un-blacklists.
  Knobs (srt/environ.py:954-957): `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S`=30.0, `..._MAX_INTERVAL_S`=300.0, `..._IDLE_TIMEOUT_S`=600.0.
- s6-p16d8 p0 DP3: "Session 10.245.155.20:15652 failed." 22:08:15 -> "recovered via probe; un-blacklisted" 22:08:27 (12 s blacklist),
  15 request failures in that window.
Candidate lever (untested): a shorter `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S` (e.g. 1-2 s) should shorten the blacklist window and
so the number of requests failed per transport event. It does not address the underlying RDMA retry exhaustion (Mooncake).

## s6-p16d8 c2048: p3 (v3-027) ~3 min prefill stall at point start (observation only)
- Last "Prefill batch" 22:55:52 -> next 22:58:45; v3-027 all 8 GPUs 0% in 3 readings at 22:56:54-57; p3 queue 250, running 6; d1 0 running.
- py-spy 22:57:38-22:58:22: DP0/DP1/DP3 in rocr BusyWaitSignal::WaitRelaxed under DeepseekV4HipRadixBackend._build_late_layer_tail_metadata
  (deepseek_v4_backend_hip_radix.py:2266, init_forward_metadata of the next extend). DP2 first in aiter pybind arg conversion, then in
  triton JITFunction.run -> HIPBackend.get_tensor_specialization (_mxfp8_e4m3_quantize_triton, MQALayer._project_wo_b), then also in
  the same BusyWaitSignal. Resumed by itself at 22:58:45 (GPUs 100%).
- Same stack as the earlier s3w chunk-131072 prefill collapse and the same HSA wait signature as the 20:48Z startup hang on this node.
  Cause not established (candidates to measure: runtime Triton JIT for a new shape on one rank; node-specific).

## s6-p16d8 c2048 burst B3 (23:08-23:09Z): ~336 failures, all INTO B d0 (10.245.149.42), from p0+p1 (A) and p3 (C)
- finishDestroy timed out (~30.1-30.9 s, outstanding WRs) at 23:08:37-38 on p3 (C) and p1 (A) -> stall onset ~23:08:07 on several
  endpoints towards B at once; p0 DP2 had a second one at 23:09:19.
- Prefill-side blacklists of B d0 sessions (16459/16673/15652) recovered via probe at 23:08:54-57 (p3, p0, p1); p0 DP2 re-failed
  23:09:18 and recovered 23:09:27.
- d0: "Deferred KV release ... timed out after 30.0s without a full drain ack from prefill" 23:09:07-48; passive "Re-establish
  connection" / "Retiring endpoint" towards C at 23:10:04 and 23:10:48, then "Received RDMA ready ACK".
- p3 "retry counter exceeded" 17 -> 60 within ~1 min.
Observation: several senders on two different nodes lost their endpoints towards the same receiver NIC (B ionic_2) within the same
~1 s, unlike B1/B2 (single sender->receiver pairs). Points at the receiver side or the path into B for this event; not established.
The client reported errors=0 at that time (warmup wave 2); how warmup failures count in the score is not verified.

## ionic_2 hw_counters delta 21:18Z -> ~23:23Z (B v3-136, C v3-027; whole nodes held by us, so traffic is ours)
| counter (delta) | B v3-136 | C v3-027 |
|---|---|---|
| req_tx_retry_excd_err | 14 | 66 |
| tx_rdma_ack_timeout | 331,385 | 323,108 |
| req_rx_cqe_err | 172 | 293 |
| req_rx_pkt_seq_err | 426,576 | 165,546 |
| resp_rx_outouf_seq | 4,266,110 | 8,866,755 |
| resp_tx_pkt_seq_err | 1,585,458 | 4,383,029 |
| rx_rdma_ecn_pkts | 667,452,591 | 4,560,925,345 |
| tx_rdma_cnp_pkts | 304,781,061 | 1,865,317,006 |
| rx_rdma_cnp_pkts | 654,161,934 | 121,232,340 |
Observations only: C's NIC counted 66 retry-exhausted requests in ~2 h (logs: p3 "retry counter exceeded" 17 -> 60 over the same
span) and received ~4.56e9 ECN-marked packets (6.8x B's); ~330k ACK timeouts on each NIC. The ECN/CNP volume says DCQCN congestion
control is active on both paths. Whether congestion is what exhausts the retries is not established.

## s6-p16d8 c2048 queue time-average (gauges.txt, profiling window 23:22:30Z -> ~23:45Z, sums over 4 DP ranks per engine)
| engine | waiting | running | P inflight (sending) | D transfer queue | D prealloc queue | gen tok/s |
|---|---|---|---|---|---|---|
| p0 | 152.0 | 10.0 | 12.9 | | | |
| p1 | 160.5 | 9.1 | 12.1 | | | |
| p2 | 161.1 | 9.2 | 10.8 | | | |
| p3 | 148.8 | 9.4 | 11.3 | | | |
| d0 | 0 | 338.6 | | 340.3 | 0.4 | 20,522 |
| d1 | 0 | 359.8 | | 361.9 | 23.2 | 20,888 |
Arithmetic: P waiting+running+inflight = 622.4+37.7+47.1 = 707.2; D transfer queues = 702.2. The D transfer queue holds about the same
number of requests as the whole P backlog, consistent with D pre-allocating at bootstrap and then waiting for P to prefill and send.
Per-engine P waiting (~150-160) is ~16x P running (~9-10). Reading (from these averages only): at c2048 requests spend most of their
pre-decode time queued at P. A per-request time split (queue_time histograms) has not been computed.

## Do the B3 warmup KV failures count in the c2048 score? (client.log, 04:50Z)
- Warmup phase: "Phase warmup (warmup) complete | completed=22,673, cancelled=0, errors=0" (23:22:21Z) -> B3's ~336 server-side KV
  failures (23:08-23:09Z) did NOT surface as client errors in warmup. How the client saw those requests complete is not established.
- Profiling phase: "completed=165,142, cancelled=1,012, errors=0"; "Processed 165123 valid requests and 19 errors (165142 total)".
  165,123 + 19 + 22,673 = 187,815 = the summary's total.
- Summary "442 error dropped": not equal to 19 and not from warmup; what it counts (e.g. cancelled/aborted at window end) is not verified.
