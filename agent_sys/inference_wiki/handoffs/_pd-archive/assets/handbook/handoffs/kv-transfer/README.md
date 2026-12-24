# KV transfer (Mooncake over RDMA / HIP IPC)

Only correctness-qualified positive effects and the controls needed to interpret them.

This is the overview handoff of the KV-transfer branch: everything between "the prefill leg finished computing a request's KV" and "the decode leg holds that KV and can start decoding". It covers the transport (Mooncake over RoCE RDMA cross-node, Mooncake HIP IPC / XGMI same-node), the NIC/rail routing, the SGLang sender path (transfer queues, chunk events, DCP packing), the metrics that describe it, and its failure modes (timeouts, wedges, stale sessions).

Transferability: **[agnostic structure; Mooncake / ionic leaves are specific]**. The decision procedure and the lessons transfer to any PD-disaggregated deployment; the env-var names, NIC names and patch details are specific to SGLang + Mooncake on MI355X with AMD ionic RoCE NICs.

Takeaway for a new model: in an agentic multi-turn workload the whole context KV is re-sent on every turn (GLM-5.2: about 5-8 GB per request), so KV transfer looks like the obvious suspect. Before anything else compute wire demand = per-token KV cell x mean ISL (whole context, decode radix off) x qps and compare it with the summed rail line rate. GLM-5.2 (MLA+fp8, ~48-55 KB/token) used ~8 %; a bf16 GQA cell can be ~6.8x larger (bottleneck-diagnosis.md section 2.2), so the send-boundary-first order below holds only when demand is well below line rate. On GLM-5.2 the wire was never the limit (1 s NIC counters over a ~2-min window of llr7r, the profiled replicate of the 41.7k llr7 config: 8.2 % of line rate on average, 0 retransmits; single sample; the dcpx series showed 2.5-3.9 GB/s per rail over full runs). What did limit or break transfer was always at the send boundary or in routing: (1) unreachable NIC pairs on a rail-isolated fabric, (2) receive-side NIC drops under cross-socket writes and NIC fan-in (a teammate's RCA, second-hand), (3) a degenerate sender-queue shard key that left one transfer worker active per prefill rank, (4) a staging (pack) kernel that waited behind compute on the default stream, (5) a slow same-node HIP peer-copy path. So: first make every prefill-rank x decode-rank pair transfer correctly, then diagnose with the sender's own queue and sub-step timers, and only then consider bandwidth. A transfer fix raises throughput only when transfer is on the critical path; when decode is the bottleneck it moves TTFT, not the score.

## Source and conditions

Original recorded handoff: `kv-transfer`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience dcp-fanout-rails-kv-transfer-16](../../../../../../graph/routes/dcp-fanout-rails.json). Source locator: line:258 (kv-transfer-16). 0 transfer failures
- [Qualified source experience mooncake-mr-chunk-limit-kv-transfer-05](../../../../../../graph/routes/mooncake-mr-chunk-limit.json). Source locator: line:247 (kv-transfer-05). ionic rejects 2 GiB MRs (EINVAL); 1 GiB works

## Procedure

Decision guide for a new model (ordered; each step names the child or sub-item that holds the detail).
`items/command` contains the diagnostic and probe commands in placeholder form. The steps are guidance, not a
checklist to complete: skip what the analysis already answers, and spend GPU hours only on an experiment that can
discriminate between named hypotheses. The fabric-correctness steps (2 and 7) are the ones not to skip.

0. **Analyse before any costly transfer run** (see "Open directions" for the list): read the send path
   (`disaggregation/prefill.py` `send_kv_chunk`, `common/conn.py` queue shard and `required_dst_info_num`) with
   LSP/serena, search upstream issues/PRs, and read the NIC counters and queue gauges of a run you already have. If
   wire demand is far below line rate and the prefill outbound queue is shallow, a transfer experiment is
   unnecessary; go to the binding stage instead.
1. **Size the problem (5 min).** KV bytes per request = context tokens x KV bytes/token (all layers, including
   any indexer / auxiliary state). For agentic multi-turn traffic assume the full context is re-sent every turn
   unless the decode leg has a working prefix cache (`context-resend-decode-radix`). Transfer demand =
   qps x bytes/request; compare with the NIC line rate. On GLM-5.2 this was ~5-8 GB/request and still only 8 %
   of line rate.
2. **Fabric bring-up before any tuning.** Measure the NIC reachability matrix (which local NIC reaches which
   remote NIC) and run a byte-checked GPU-memory transfer per GPU in both directions.
   - Rails isolated and prefill rank i always talks to decode rank i (symmetric layout, router DP-rank affinity on)
     -> `rail-pinning` (per-GPU `--disaggregation-ib-device` JSON map, explicit `MC_TE_FILTERS`, `MC_GID_INDEX`).
   - Any layout where a prefill rank talks to other decode ranks (affinity off, asymmetric P/D sizes, PP prefill,
     DCP / context-parallel decode) -> `cross-rank-fix` (Mooncake dest-local rail + dest-pinned HCA,
     `MC_IB_TIMEOUT=18`) and the fan-out rules in sub-item `dcp-fanout-rails`.
   - Check the NIC driver's memory-registration limits and that every Mooncake env var you set is read by the
     binary (sub-item `mooncake-ionic-limits`; `MC_MAX_MR_SIZE=1073741824` on ionic).
   - After every partial restart: restart the peers too and run a transfer smoke covering every P-rank x D-rank
     pair (sub-item `transfer-timeouts`).
3. **Choose same-node vs cross-node with a measurement, not an assumption.** Same-node PD over HIP IPC was
   slower than the same config split cross-node over RDMA (`same-node-hip-ipc`: +14.4 % / +16.9 % for cross-node; confounded: node pair, NUMA, ISL; see
   `shape-same-vs-cross-node`).
   Verify which transport Mooncake actually selected (startup log census).
4. **Decide whether transfer is on the critical path** (sub-item `transfer-metric-semantics`): sample NIC hardware
   counters at 1 s on both ends (bytes, retx, ack timeouts); read the prefill outbound queue (`#inflight-req`)
   against the decode `#transfer-req`; correlate per-request transfer latency with size and with scheduler
   iteration time. Size-independent latency = control-plane (polling / PP consensus), not bandwidth. A long
   prefill bootstrap / decode alloc tail = decode KV capacity, not the network.
5. **If the sender is the bottleneck, instrument the send boundary** (tool node `transfer-instrumentation`):
   count active transfer workers per prefill rank (py-spy) -> `sender-queue-shard`; time pack / RDMA call / sync
   sub-steps -> `dcp-pack-fix` (DCP / any staging kernel); check per-chunk event gating -> sub-item
   `transfer-event-gating`.
6. **Reduce bytes only if transfer or decode-KV churn still matters**: decode prefix reuse
   (`context-resend-decode-radix`); on GLM-5.2 it cut transfer bytes ~19x at p50 but cost -4 % through DP-rank
   imbalance and is blocked by MTP on stock SGLang.
7. **Count transfer timeouts and failures in every run** (sub-item `transfer-timeouts`) and treat a rising count as
   a red flag even when the score looks fine.

Decision rule for any transfer lever (a guideline): keep it when the AgentX score (or qps) improves beyond the
run-to-run band (about 3 % on GLM-5.2) with TPOT / TTFT / stage histograms consistent; a lever that only shortens the
transfer stage while TPOT rises (same-node shard, `sender-queue-shard`) or only improves TTFT on a decode-bound run
(`transfer-event-gating`) is neutral, not a win. If two or three transfer one-knob changes in a row land inside
the band, stop polishing this lever: re-diagnose the binding stage and consider the structural options in "Open
directions".

## Applicability

Overview of the KV-transfer branch for GLM-5.2 PD serving (MLA + DSA latent KV in fp8) with SGLang v0.5.19, v0.5.21 and v0.5.22-based ROCm images and Mooncake (`faae8dd4` + PR #4340 port, later with the dest-local-rail, IB-timeout and dest-pinned-HCA patches) on MI355X nodes with 8 AMD ionic RoCEv2 NICs on a rail-isolated fabric, cross-node over RDMA and same-node over HIP IPC, on AgentX multi-turn traces. The admitted results are scoped to transfer reliability: a 1 GiB MR cap (`MC_MAX_MR_SIZE=1073741824`) restored ionic memory registration in a second-hand registration test, and the dcpx6 fan-out configuration registered all four rails on both legs with no transfer failures (the rail-pinning effect was not isolated). The decision procedure transfers to other PD deployments; env names, NIC rules and patch details are specific to SGLang + Mooncake on ionic RoCE.

## Watch out

1. Compute the wire budget before tuning the wire: on GLM-5.2 the RDMA links were never the limit, so time the sender's queue, pack and sync sub-steps before buying bandwidth or tuning rails for throughput. A larger KV cell (for example bf16 GQA) can push demand toward line rate and change that order.
2. Transfer latency and speed metrics bundle queueing, polling lag and PP consensus waits, and the decode transfer wait includes the prefill queue and forward; never derive bandwidth from a wait or from `kv_transfer_speed_gb_s`, and never add prefill and decode percentiles.
3. An env var the binary does not read gives a void result: `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF` and `MC_HIP_STREAM_PRIORITY` were read nowhere in Mooncake `faae8dd4`, and the stock v0.5.22 engine lacked `MC_ENABLE_DEST_LOCAL_RAIL` and `MC_IB_TIMEOUT`. Grep the shipped engine (`env_knobs_read_by_binary`) before relying on any `MC_*` setting, including a kit's defaults.
4. In a same-node deployment never set `MC_USE_HIP_IPC=0` (segfault in `register_memory`) or `MC_DISABLE_HIP=1` (same-host RDMA moved nothing across devices), and do not "correct" `MC_DISABLE_HIP_TRANSPORT` to `MC_DISABLE_HIP`.
5. On ionic NICs register memory in 1 GiB chunks (`MC_MAX_MR_SIZE=1073741824`): 2 GiB memory regions fail with EINVAL, which looks like random transfer failures after a restart. dma-buf settings are cluster- and driver-specific.
6. On a rail-isolated fabric an independent HCA choice at the two ends gives unreachable NIC pairs, so pin rails or use the dest-local-rail and dest-pinned-HCA Mooncake patches (`cross-rank-fix`) for any cross-rank pattern (affinity off, PP, DCP, asymmetric P/D). Layout changes also change transfer parallelism, for example a destination-port shard key collapses to one worker under a DP1/DCP decode.
7. Restart prefill, decode and router together, then run `transfer_smoke` over every prefill-rank x decode-rank pair; a rail error right after a peer abort is an effect, not a fabric fault. Count 1800 s `KVPoll.WaitingForInput` timeouts and transfer failures every run as symptoms, and do not raise `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` to hide them.
8. A faster transfer is not a higher score when decode is the bottleneck and can raise TPOT or prefill forward time, so judge a lever on score, qps, TTFT/TPOT and stage histograms beyond the ~3 % band (all throughput numbers here use simulated MTP acceptance). Removing a producer wait (pack no-wait, early non-final sends) needs proof that the KV is written on every send path.
