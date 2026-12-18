# Optimization path inventory

**Tags** `scope:di` `goal:max-tput` `kind:index` `model:glm-5-2` `method:source-review`

The 172 primary entries cover every variant row in sections 0b–8 of the
[original GLM-5.2 lever catalog](../../../../handoffs/_pd-archive/assets/handbook/handoffs/glm52-case-study/items/references/levers-catalog.md).
A row can contain several comparisons, several knobs in a bundle, or an untested proposal.
Separate variants for the same setting stay visible when they were tried under different regimes.
Each entry retains applicability, the measured or proposed result with its units, exact historical
verdicts and evidence classes, risk, source-row location, and graph evidence.

Read the category's diagnostic signal and first experiment before selecting a variant.
The linked graph node or handoff provides original controls and deployment context.
Most historical GLM-5.2 throughput observations used simulated acceptance. The original
metric, scope, reported risk and experiment boundary still apply.

Run these commands from the Infera checkout.

```bash
python3 agent_sys/inference_wiki/utils/paths.py list --tag stage:kv --status rejected
python3 agent_sys/inference_wiki/utils/paths.py list 'write_back' --topic hierarchical-cache
python3 agent_sys/inference_wiki/utils/paths.py show kv-transfer-01
python3 agent_sys/inference_wiki/utils/paths.py stats
```

## Counts and scope

| Topic | Variants |
| --- | ---: |
| [Concurrency and workload](#concurrency) | 2 |
| [Deployment placement and P:D shape](#deployment) | 13 |
| [Router affinity and load balancing](#router) | 12 |
| [Prefill pipeline parallelism](#prefill-parallelism) | 8 |
| [Prefill scheduling and chunk size](#prefill-scheduling) | 7 |
| [Prefill device KV and reusable prefix capacity](#prefill-device-kv) | 8 |
| [OffloaderV2 and expert-weight residency](#expert-offload) | 6 |
| [Prefill HiCache and host KV tiers](#hierarchical-cache) | 15 |
| [Mooncake transport and KV preparation](#kv-transfer) | 22 |
| [Decode DPA, DCP, TP and EP layout](#decode-layout) | 12 |
| [Decode collectives and rank coordination](#decode-collectives) | 8 |
| [Decode batch admission and CUDA graph shapes](#decode-graphs) | 7 |
| [Decode admission and KV allocation policy](#decode-admission) | 6 |
| [Decode frontend and host CPU](#decode-frontend) | 6 |
| [Speculative decoding and draft precision](#mtp) | 8 |
| [GEMM retune, attention kernels and KernelForge](#kernels) | 19 |
| [GPU memory, KV budget and scratch](#memory-budget) | 13 |

**Primary verdicts**, counting each row once.

| Normalized verdict | Entries |
| --- | ---: |
| fixed | 12 |
| info | 18 |
| kept | 41 |
| mixed | 13 |
| neutral | 21 |
| open | 26 |
| rejected | 39 |
| void | 2 |

A mixed source verdict is counted once above, and a query for any constituent status
can find it. Filter `evidence:experiment`, `evidence:second-hand`, `evidence:external`,
`evidence:code` or `evidence:inference` by exact tag. A qualified verdict or a second-hand
result retains its complete source wording. Comparison flags match explicit language
in the source and are a screening aid. Read the actual comparison before reusing a score.

| Other source tables retained in the dataset | Rows | Counting rule |
| --- | ---: | --- |
| Headline recap | 13 | The source recaps selected levers. |
| Quality hazards | 9 | Overlapping conditions for promotion. |
| Enablers | 14 | Startup, capacity or integration prerequisites. Their effects may overlap primary variants. |
| Measurement confounds | 8 | Controls for interpreting a run. |
| Follow-up | 13 | Proposed or unresolved work. Several entries combine ideas. |
| [Case rejection ledger](../../../../handoffs/_pd-archive/assets/handbook/handoffs/glm52-case-study/items/references/case-glm52.md#5-rejected--neutral-ledger--nodecase-rejected-ledger) | 34 | Separate case view. Its rejections and neutral results can repeat primary variants. |

Use [paths.json](../paths.json) for the complete structured entries and ancillary data.
The source snapshot fixes row order. Path IDs identify a row in that snapshot. Compare
the referenced experiment directly before merging or deduplicating variants across regimes.

<a id="concurrency"></a>

## Concurrency and workload

**Discriminate.** Separate a real capacity cliff from a slower request mix and selection of short surviving requests.

**First experiment.** Bracket the warm operating point by changing one lane count. Hold traffic, ISL and measurement windows fixed.

**Readout.** Compare completed turns/s, input and output tok/s/chip, TTFT/TPOT tails, dropped requests and P/D queue growth. Re-bracket after a stack change.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `concurrency-01` | Client concurrency `CONC` (closed-loop lanes); re-sweep after a structural win or a large capacity / step-time change | kept (method) · E | `concurrency-sweep`, `saturation-signatures` |
| `concurrency-02` | Concurrency on a teammate P8D8 (C80 -> C112) | rejected · S | `saturation-signatures` |

<a id="deployment"></a>

## Deployment placement and P:D shape

**Discriminate.** Identify whether a straggler leg, the KV path or a wider shard layout limits the stack. Check device and NIC NUMA placement.

**First experiment.** Compare one placement, parallelism or allocation shape at comparable load per leg, then sweep the new stack. Keep node-pair and bundle effects explicit.

**Readout.** Report service rate separately per leg and normalize throughput by every allocated P and D GPU. Compare KV p50/p90 and waiting time before assigning the gain.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `deployment-01` | Put P and D on different nodes (RDMA rail i <-> i) instead of the same node (HIP IPC/XGMI) | kept · E | `shape-same-vs-cross-node` |
| `deployment-02` | Wider TP per leg (P8D8 vs P4D4) | rejected · I/S | `shape-tp-width` |
| `deployment-03` | Narrower decode (P8D4 vs P8D8, 12 vs 16 GPUs) | kept · S | `shape-tp-width` |
| `deployment-04` | P:D ratio and instance count | kept/info · S | `shape-pd-ratio-instances` |
| `deployment-05` | P:D > 1 or DEP (expert-parallel) decode on our 4+4 | open · O | `shape-pd-ratio-instances`, `case-external-references` |
| `deployment-06` | 4+4: one PP4xTP1 prefill + one TP4/DPA4 EAGLE decode, cross-node | kept · E/S | `shape-4plus4-pp4-dpa4` |
| `deployment-07` | Aggregated (non-PD) TP4+DPA4 instead of PD | info · S | `shape-pd-vs-aggregated` |
| `deployment-08` | Aggregated: write_back + mem 0.92 | kept · S | `shape-pd-vs-aggregated` |
| `deployment-09` | Prefill delayer max-delay-passes (aggregated) | kept (120) / rejected (20) · S | `prefill-delayer-agg` |
| `deployment-10` | `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1` (aggregated) | rejected · S | `prefill-delayer-agg` |
| `deployment-11` | Delayer piggyback patch (aggregated) | rejected · S | `prefill-delayer-agg` |
| `deployment-12` | Prefill `--max-running-requests 16` (from an InferenceX GB300 recipe) | open · O | `prefill-delayer-agg` |
| `deployment-13` | Single-NUMA GPU quad + its NUMA-local NICs; route around node defects | info · E | `gpu-nic-numa-selection` |

<a id="router"></a>

## Router affinity and load balancing

**Discriminate.** Compare cache locality with queued token/KV load by rank. Equal request counts can hide a hot rank and a stale cache directory can hide reuse.

**First experiment.** Inspect actual pick changes and worker cache notices in a short matched trace. Toggle one routing affinity, score or control in live traffic only after confirming activation.

**Readout.** Track picks, prefix hit/miss, D prealloc wait, failed requests and which ranks have free KV. Separate a legitimate dispatch improvement from a fast-failing rank absorbing picks.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `router-01` | `--router-policy kv-aware`, `--kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2` | kept · E/C | `router-kv-aware-recipe` |
| `router-02` | PD DP-rank affinity (prefill rank i -> decode rank i; `INFERA_PD_DP_RANK_AFFINITY`) | fixed, later superseded · E/S | `router-dp-rank-affinity` |
| `router-03` | Prefill session affinity `--session-affinity prefill` | kept · S | `router-prefill-session-affinity` |
| `router-04` | Decode session pinning (`--session-affinity both`) | rejected · E | `router-prefill-session-affinity`, `context-resend-decode-radix` |
| `router-05` | R1: release prefill routing accounting at prefill completion (`--pd-prefill-guard-release completion`, Infera PR #185) | kept · S | `router-r1-guard-release` |
| `router-06` | R2: decode DP rank by in-flight input/KV demand (`--decode-input-demand on`, Infera PR #188) | kept · E/S | `router-r2-decode-demand` |
| `router-07` | Decode request weight (`--decode-request-weight 1000000`, Infera PR #213) | kept (teammate) · S | `router-r2-decode-demand`, `decode-dp-balance` |
| `router-08` | R2 decode hit credit 0.5 (with decode KV events) | neutral · S | `router-rejected-scores` |
| `router-09` | R4 effective-work prefill score | rejected · S | `router-rejected-scores` |
| `router-10` | Dynamo-style first-pick prefill score | rejected · S | `router-rejected-scores` |
| `router-11` | R3 GPU/host tiered-cache directory (shadow mode) | open · S | `router-rejected-scores` |
| `router-12` | Router `--breaker-failure-threshold 0` | open · C | `case-rejected-ledger` |

<a id="prefill-parallelism"></a>

## Prefill pipeline parallelism

**Discriminate.** Look for P-rank imbalance, stage bubbles and queue growth at the same offered workload. Distinguish topology from overlap or MTP settings.

**First experiment.** Sweep both P configurations using a fixed D stack. For a PP knob record per-stage progress, last-chunk ordering and the actual flag setting.

**Readout.** Read P queue p90, batch/s, GPU idle gaps and D starvation. One isolated toggle supports attribution. Use long-needle checks for ordinary iterations and strict repeated evaluation at milestones.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `prefill-parallelism-01` | PP4 x TP1 prefill (`--tp-size 1 --pp-size 4 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, chunk 8192) instead of TP4/DPA4 | kept · E/S | `prefill-pp4-tp1` |
| `prefill-parallelism-02` | PP integration fixes (non-first stage reads `config.hidden_size`; DP-rank affinity off; count TP*PP in per-GPU score) | fixed · E | `pp-integration-pitfalls` |
| `prefill-parallelism-03` | Layer split 19/19/20/20 (vs 20/20/20/18) | rejected · S | `pp-lockstep-bubbles` |
| `prefill-parallelism-04` | `--pp-async-batch-depth 1` | kept · E/S | `pp-async-batch-depth` |
| `prefill-parallelism-05` | `--pp-async-batch-depth 2` | rejected · E | `pp-async-batch-depth` |
| `prefill-parallelism-06` | `SGLANG_PP_COMM_OVERLAP=1` (PP tensor comm on a dedicated stream) | kept (unsafe) · E | `pp-comm-overlap`, `best-stack-garble` |
| `prefill-parallelism-07` | `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` | rejected · E | `pp-comm-overlap` |
| `prefill-parallelism-08` | E4: no early send (decouple the PP ring) | open · E | `pp-lockstep-bubbles` |

<a id="prefill-scheduling"></a>

## Prefill scheduling and chunk size

**Discriminate.** Separate queue delay caused by long cold input from forward service time, and separate PP from DPA chunk semantics.

**First experiment.** Change one policy or chunk size at comparable C. Include a long cold input in the short interaction check to detect starvation that a warm average hides.

**Readout.** Read PP stage cadence, P queue p90, TTFT by ISL band, cache reuse and long-request timeouts. A shorter step with a slower queue warrants re-bracketing.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `prefill-scheduling-01` | `--schedule-policy shortest-prefill-first` (SPF) | kept · S/E | `prefill-spf` |
| `prefill-scheduling-02` | PP4 chunk 16384 -> 8192 | kept · S | `prefill-chunk-size` |
| `prefill-scheduling-03` | PP4 chunk 8192 -> 16384 | rejected · E | `prefill-chunk-size` |
| `prefill-scheduling-04` | PP4 chunk 8192 -> 4096 | rejected · E | `prefill-chunk-size` |
| `prefill-scheduling-05` | DPA prefill chunk 4K -> 8K per rank | rejected · S | `prefill-chunk-size` |
| `prefill-scheduling-06` | DPA prefill chunk 32768 -> 65536 (8192 -> 16384 per rank) | void · E | `prefill-chunk-size` |
| `prefill-scheduling-07` | (fact) `--chunked-prefill-size` is global and divided by the DP size | info · E | `prefill-chunk-size` |

<a id="prefill-device-kv"></a>

## Prefill device KV and reusable prefix capacity

**Discriminate.** Check cache evictions, warm prefix hit rate and usable post-graph KV rather than nominal device memory. Identify the P-bound operating point.

**First experiment.** Change one cache budget or reclaim behavior under equal warm-cache and request-mix conditions. Use non-faithful capacity probes only to identify a resource limit.

**Readout.** Compare tokens available, reuse and reload cost, P queue and TTFT. A capacity gain alone has no established throughput or model-quality benefit.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `prefill-device-kv-01` | (diagnosis) Prefill device KV per DP rank orders the score | info · E | `prefill-kv-capacity` |
| `prefill-device-kv-02` | Expand prefill GPU KV 3.14M -> 3.40M tokens/rank (P8D8) | neutral · S | `prefill-kv-capacity` |
| `prefill-device-kv-03` | Prefill `--mem-fraction-static` 0.85 -> 0.88 | kept · E | `prefill-mem-fraction` |
| `prefill-device-kv-04` | Prefill mem 0.88 -> 0.90 (pf90) | kept · E | `prefill-mem-fraction` |
| `prefill-device-kv-05` | Prefill mem 0.92 (pf92) | open · E | `prefill-mem-fraction` |
| `prefill-device-kv-06` | Prefill mem 0.91 on the 48k stack | open · I | `prefill-mem-fraction`, `case-open-items` |
| `prefill-device-kv-07` | Teammate: prefill mem 0.88 + HiCache 400/200 GB | kept · S | `prefill-kv-capacity` |
| `prefill-device-kv-08` | (probe) Free weight HBM on one leg with synthetic expert truncation, plus a KV-capped control | info (probe, not deployable) · E | `capacity-probe-truncation` |

<a id="expert-offload"></a>

## OffloaderV2 and expert-weight residency

**Discriminate.** Estimate the KV capacity freed by lower resident MoE weight memory and the cost of onload. Check the preshuffled-kernel and allocation path.

**First experiment.** Hold device KV demand and topology steady while toggling the offloaded group schedule. Inspect host/device traffic, cache size and P service time.

**Readout.** Report peak memory, total device KV, copy time, cache hit and served throughput. Re-evaluate per-topology trade-offs before applying a finding from another P layout.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `expert-offload-01` | `--offload-group-size G --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` (prefill) | neutral (same-node) · E | `offloaderv2` |
| `expert-offload-02` | OffloaderV2 group 3 vs group 4, cross-node C56 | kept · E | `offloaderv2` |
| `expert-offload-03` | `--offload-prefetch-step 2` | neutral · E | `offload-ratio-h2d` |
| `expert-offload-04` | `--offload-num-in-group K>1` | rejected · C | `offload-ratio-h2d` |
| `expert-offload-05` | Keep OffloaderV2 on the PP4 prefill | rejected · S/I | `offloaderv2` |
| `expert-offload-06` | `is_shuffled` attribute carried onto onloaded device tensors (sglang PR #45484) | fixed · C/E | `offload-is-shuffled` |

<a id="hierarchical-cache"></a>

## Prefill HiCache and host KV tiers

**Discriminate.** Distinguish insufficient retained prefixes from a write fence, lookup miss or host-copy pressure. A machine can have room in DRAM while a PP stage still stalls in eviction.

**First experiment.** Sweep one host-tier budget, I/O policy, write mode or synchronization behavior under the same warm state. Track actual hits and eviction before trying a larger tier.

**Readout.** Compare hit by tier, tokens evicted, write/read wait and P TTFT. Verify durable prefix reuse and the operational DRAM budget for the retained setup.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `hierarchical-cache-01` | `--enable-hierarchical-cache` on the prefill | kept · S | `hicache` |
| `hierarchical-cache-02` | `--hicache-size` 450 -> 360 GB/rank | rejected · E | `hicache-size` |
| `hierarchical-cache-03` | `--hicache-size` 450 -> 50 GB/rank | info · E | `hicache-size` |
| `hierarchical-cache-04` | `--hicache-size` 250 -> 500 GB/rank (teammate, 48k stack) | rejected · S | `hicache-size`, `hicache-evict-headroom` |
| `hierarchical-cache-05` | HC300 + E1 vs E1 at 250 GB | neutral · S | `hicache-evict-headroom` |
| `hierarchical-cache-06` | Host size on a synthetic 8-expert model (v0.5.19) | info · E | `hicache` |
| `hierarchical-cache-07` | `--hicache-write-policy write_back` (vs write_through) | kept · S/E | `hicache-write-policy` |
| `hierarchical-cache-08` | `write_through_selective` | rejected · E | `hicache-write-policy` |
| `hierarchical-cache-09` | `--hicache-io-backend direct` / `--hicache-mem-layout page_first_direct` | rejected · E | `hicache-write-policy` |
| `hierarchical-cache-10` | E1: `SGLANG_EVICT_HEADROOM_TOKENS=524288` (evict with headroom; patch) | kept · S | `hicache-evict-headroom` |
| `hierarchical-cache-11` | E2: `SGLANG_HICACHE_NO_WRITE_FENCE=1` (D->H backup does not wait for the running forward) | open · S | `hicache-evict-headroom` |
| `hierarchical-cache-12` | `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | fixed · E | `hicache-host-pool` |
| `hierarchical-cache-13` | GTT host pool (sglang PR #42553) | open · E/S | `hicache-host-pool` |
| `hierarchical-cache-14` | sglang PR #37152 (ROCm HiCache JIT copy widening, K-only host pool) | open · E | `hicache-host-pool` |
| `hierarchical-cache-15` | Async CPU KV tier (Mooncake Store) / HiCache load timing under PP (P26) | open · O/S | `async-cpu-tier` |

<a id="kv-transfer"></a>

## Mooncake transport and KV preparation

**Discriminate.** Break D waiting into upstream production, send-queue delay, metadata packing, posting and completion. Compare actual link utilization with time spent waiting.

**First experiment.** Match roles, rails and KV layout. Inspect a short trace first, then isolate the implicated CPU pack, stream fence, queue shard or transport setting.

**Readout.** Measure pack/send/complete p50/p90, timeouts, error rates and matched TTFT. Confirm a change in the timed phase before crediting total throughput.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `kv-transfer-01` | Same-rail NIC pinning: per-GPU JSON `--disaggregation-ib-device` keyed by container-local index, `MC_TE_FILTERS`, `MC_GID_INDEX=1` (IPv6-only rails), router DP-rank affinity | fixed · E | `rail-pinning` |
| `kv-transfer-02` | Cross-rank fix: Mooncake dest-local rail + dest-pinned HCA patches, `MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18` (Infera PR #187, Mooncake PRs #4540/#4541) | fixed · S | `cross-rank-fix` |
| `kv-transfer-03` | `MC_IB_TIMEOUT` 18 -> 20 / 24 | rejected · S | `cross-rank-fix` |
| `kv-transfer-04` | `SGLANG_ENABLE_FAILED_SESSION_PROBE=1` (interval 30 s) | info · E/S | `cross-rank-fix` |
| `kv-transfer-05` | `MC_MAX_MR_SIZE=1073741824` | fixed · E/S | `mooncake-ionic-limits` |
| `kv-transfer-06` | `MC_NUM_QP_PER_EP=1` (one QP per endpoint) | open · C/S | `mooncake-ionic-limits` |
| `kv-transfer-07` | `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF`, `MC_HIP_STREAM_PRIORITY` | void · C | `mooncake-ionic-limits` |
| `kv-transfer-08` | Force same-node HIP IPC transport (`MC_TE_FILTERS=<non-existent device>`; never `MC_DISABLE_HIP=1` or `MC_USE_HIP_IPC=0`) | info · E | `same-node-hip-ipc` |
| `kv-transfer-09` | High-priority / more HW queues for HIP copy streams (`MC_HIP_STREAM_PRIORITY=high` patch; `GPU_MAX_HW_QUEUES=16` + `MC_HIP_NUM_STREAMS=8`) | open · E | `same-node-hip-ipc` |
| `kv-transfer-10` | Mooncake PR #4340 (HIP IPC interior registration) | fixed · E | `same-node-hip-ipc` |
| `kv-transfer-11` | hipMemcpyAsync shim (log-only) | neutral · E | `same-node-hip-ipc` |
| `kv-transfer-12` | Hashed-room sender transfer-queue shard (`SGLANG_DISAGGREGATION_QUEUE_SIZE=4`; local conn.py patch; upstream draft sglang PR #42163) | kept (DCP) / rejected (DPA, user) · E | `sender-queue-shard` |
| `kv-transfer-13` | Record the non-final chunk event at launch, not after the next batch (local patch, `<OWNER>_NONFINAL_EVENT`) | neutral · E | `transfer-event-gating` |
| `kv-transfer-14` | Layer-group parallel transfer per chunk (`<OWNER>_XFER_PAR=k`) | rejected · E | `transfer-event-gating` |
| `kv-transfer-15` | D17: gate non-final PP chunk sends on the forward stream | open · C | `transfer-event-gating` |
| `kv-transfer-16` | Fan-out rails for a DCP decode (both legs register all 4 NICs; sender posts on the receiver-pinned HCA; rebuilt Mooncake) | kept · E | `dcp-fanout-rails` |
| `kv-transfer-17` | DCP pack fix: cached device metadata + priority -1 gather stream + no default-stream wait (replacement `dcp_pack.py`) | kept · E | `dcp-pack-fix` |
| `kv-transfer-18` | Decode radix cache + `--session-affinity both` (send only the new suffix) | rejected · E | `context-resend-decode-radix` |
| `kv-transfer-19` | Decode radix under MTP (`SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1`, teammate opt-in patch, EAGLE topk 1 only) | neutral · S | `context-resend-decode-radix`, `spec-cache-interactions` |
| `kv-transfer-20` | Unpin decode sessions (prefill-only affinity) + more decode KV (P8D4) | kept · S | `context-resend-decode-radix` |
| `kv-transfer-21` | Decode HiCache (write_through) on top of decode radix | rejected · S | `spec-cache-interactions` |
| `kv-transfer-22` | `--disaggregation-enable-kv-checksum` | info · E | `correctness-gates` |

<a id="decode-layout"></a>

## Decode DPA, DCP, TP and EP layout

**Discriminate.** Compare per-rank KV ownership and resident bytes with the critical step and producer-side transfer fragmentation.

**First experiment.** Keep P topology, concurrency, acceptance policy and rank placement stable. Compare one D layout at equal work and probe D separately if needed.

**Readout.** Track usable D KV tokens, uneven rank pressure, prealloc wait, collectives, step time and P/D-normalized throughput. Slow D and high KV use can have different causes.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `decode-layout-01` | DCP4 decode (`--tp-size 4 --ep-size 4 --dcp-size 4`, no DPA; router DP-rank affinity off) instead of DPA4 | rejected · E/S | `decode-dpa-vs-dcp`, `case-dcp-decode-leg` |
| `decode-layout-02` | Port DCP to PD for a DSA/MLA model (draft-KV relayout, scoped guard relaxation) | fixed (enablement) / open · E | `dcp-on-pd-enablement` |
| `decode-layout-03` | DCP decode custom all-reduce on | kept · E | `dcp-step-levers` |
| `decode-layout-04` | `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` (q-proj replication) | kept · E | `dcp-step-levers` |
| `decode-layout-05` | Split DCP decode indexer, torch merge | rejected · E | `dcp-step-levers` |
| `decode-layout-06` | Split indexer with Triton sort merge | neutral · E | `dcp-step-levers` |
| `decode-layout-07` | Split indexer with Triton radix-select merge (`SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`) | kept · E | `dcp-step-levers` |
| `decode-layout-08` | `--dcp-comm-backend a2a` (vs ag_rs) | kept · C | `dcp-step-levers` |
| `decode-layout-09` | MoE EP1 vs EP4 under DCP | open · E | `dcp-step-levers`, `moe-kernel-roofline` |
| `decode-layout-10` | Infera PR #209 (ATOM recipe analysis, second-hand) DCP decode patches | info · O | `dcp-step-levers` |
| `decode-layout-11` | DP2 x DCP2 hybrid decode | rejected · E | `dp2-dcp2-hybrid` |
| `decode-layout-12` | Index-K sharding under DCP | open · C | `dcp-memory-overheads` |

<a id="decode-collectives"></a>

## Decode collectives and rank coordination

**Discriminate.** Separate communication critical-path cost from hidden overlap, graph padding and work imbalance. Verify which backend and fused path actually dispatch.

**First experiment.** Toggle one collective/backend or synchronization behavior with fixed rank mapping and capture sizes. Use a representative short stage profile.

**Readout.** Compare step cadence, collective share, per-rank work and reserved memory. Track the marker during ordinary iteration and evaluate the exact promoted configuration at release gates.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `decode-collectives-01` | Decode custom all-reduce on (drop `--disable-custom-all-reduce`) | kept (unsafe) · E/S | `custom-ar-garble` |
| `decode-collectives-02` | All-reduce capture copy-in (`SGLANG_AITER_CAPTURE_COPY_IN=1` + patch) | fixed · S | `custom-ar-garble` |
| `decode-collectives-03` | `--enable-aiter-allreduce-fusion`, `--enable-fused-qk-norm-rope` (kit defaults) | open · E | `sim-acceptance-waiver` |
| `decode-collectives-04` | `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` (decode) | neutral · E | `decode-collectives` |
| `decode-collectives-05` | QuickReduce off (prefill) | fixed · S | `collective-backend-hazards` |
| `decode-collectives-06` | `--enable-dp-lm-head` | rejected · E | `decode-collectives` |
| `decode-collectives-07` | `--enable-dp-attention-local-control-broadcast` | neutral · E | `decode-collectives` |
| `decode-collectives-08` | C4: DPA gather/reduce kernel (aiter IPC vs RCCL) | open · I | `case-open-items` |

<a id="decode-graphs"></a>

## Decode batch admission and CUDA graph shapes

**Discriminate.** Compare requests running, padded capture batch, graph/eager mode and free memory after capture rather than relying on a single batch-size limit.

**First experiment.** Hold acceptance, memory fraction and other capture settings steady. Toggle one max-running or shape setting and sample near the live concurrency frontier.

**Readout.** Record graph dispatch mix, physical/effective batch, step time, VRAM and admissions. An out-of-resources point supplies a capacity bound rather than a throughput sample.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `decode-graphs-01` | `--max-running-requests` 64 -> 96 (16 -> 24 per DP rank) | kept · E | `decode-max-running-graph-bs` |
| `decode-graphs-02` | P8D8: raise max-running and graph max 128 -> 256 | fixed · E | `decode-max-running-graph-bs` |
| `decode-graphs-03` | Set max-running = graph max bs | kept · S | `decode-max-running-graph-bs` |
| `decode-graphs-04` | Coarse capture list (11 sizes, `--cuda-graph-bs-decode`) | rejected · E | `decode-max-running-graph-bs` |
| `decode-graphs-05` | DCP decode graph max 128 -> 96, 13 capture sizes | neutral · E | `decode-max-running-graph-bs` |
| `decode-graphs-06` | Per-rank graph cap 64 -> 80 | neutral / void · E | `decode-max-running-graph-bs` |
| `decode-graphs-07` | Graph bs 1..16 + host-side DSA graph-variant choice (skip `seq_lens.max().item()`) | neutral · E | `decode-max-running-graph-bs`, `decode-frontend-cpu` |

<a id="decode-admission"></a>

## Decode admission and KV allocation policy

**Discriminate.** Distinguish D KV scarcity from rank skew or allocations arriving before the corresponding P work.

**First experiment.** Toggle one permit, inflight cap or prefill-completion policy while leaving routing, tier behavior and KV allocation limit fixed.

**Readout.** Report D prealloc and runnable waiting separately by rank, plus failures and long requests. Revisit the direction if another leg becomes the bottleneck.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `decode-admission-01` | `--disaggregation-decode-allocation-policy prefill_complete` (late decode allocation; both legs; forces prefill write_back) | rejected · E/S | `prefill-complete-policy` |
| `decode-admission-02` | "runshare" v1: cap non-running decode KV at 50 % of the pool (FIFO break) | rejected · E | `runshare-inflight-cap` |
| `decode-admission-03` | runshare v2: skip non-fitting requests + 5 s anti-starvation | rejected · E | `runshare-inflight-cap` |
| `decode-admission-04` | `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | neutral-kept · E | `decode-admission-policy` |
| `decode-admission-05` | Cut `num_reserved_decode_tokens` (512) / clip-max-new-tokens 4096 | rejected · I | `decode-capacity-closed-doors` |
| `decode-admission-06` | Decode chunked-prefill 64 (P5) | open · I | `prefill-chunk-size` |

<a id="decode-frontend"></a>

## Decode frontend and host CPU

**Discriminate.** Check active CPU, queue waiting and GPU step cadence to distinguish tokenizer, detokenizer, streaming or poll-loop pressure from a decode kernel bottleneck.

**First experiment.** Hold client mix and output cadence fixed. Change only worker count, output interval or poll policy and identify the affected CPU component.

**Readout.** Compare CPU saturation, TTFT/TPOT, interactivity and actual pipeline feed rate. Re-test an apparent throughput improvement if the stream schedule changed the workload.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `decode-frontend-01` | `--tokenizer-worker-num 4` (decode) | kept · S / neutral · E | `decode-frontend-cpu` |
| `decode-frontend-02` | `--detokenizer-worker-num 4` | neutral · E | `decode-frontend-cpu` |
| `decode-frontend-03` | `--stream-interval 30` | neutral-kept · E | `decode-frontend-cpu` |
| `decode-frontend-04` | Blocking poll in the DP controller (it busy-polls at ~100 % CPU) | neutral · E | `decode-frontend-cpu` |
| `decode-frontend-05` | Avoid decode re-tokenization (P17); API GC tuning | open · O | `decode-frontend-cpu` |
| `decode-frontend-06` | Remove per-step `.item()` D2H syncs in EAGLE verify prep (>= 0.86 ms) | open · E | `decode-frontend-cpu` |

<a id="mtp"></a>

## Speculative decoding and draft precision

**Discriminate.** Attribute draft, verify, extend and fallback time individually. Check the P-to-D draft KV contract and record acceptance mode and graph memory.

**First experiment.** Toggle one depth or draft-path setting under a stated acceptance policy. Use a short native needle check during iteration.

**Readout.** Track accepted tokens per step, wall-clock step time and P/D KV shape. Retain simulated results as timing evidence and qualify staged and final artifacts in native acceptance.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `mtp-01` | MTP depth K3 (`--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, both legs) instead of K5 (5/1/6) | kept · E | `mtp-depth` |
| `mtp-02` | Draft (NextN) MoE online FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | kept · E | `draft-quantization` |
| `mtp-03` | Draft MoE online MXFP4 | neutral · E | `draft-quantization` |
| `mtp-04` | BF16 draft MoE tuning | rejected · E | `aiter-gemm-retune` |
| `mtp-05` | NextN draft shared-experts fusion fix (fork commit) | neutral · E/S | `model-intake` |
| `mtp-06` | `index_share_for_mtp_iteration=true` (reuse DSA top-k across draft steps; both legs) | kept · E/S | `index-share-for-mtp`, `index-share-maf` |
| `mtp-07` | Prefill carries the decode's EAGLE flags (draft KV seed) | fixed/kept · S/E | `prefill-mtp-seed` |
| `mtp-08` | `SGLANG_SIMULATE_ACC_LEN` (3.61 K5 / 2.99 K3) | info · E | `sim-acceptance-waiver` |

<a id="kernels"></a>

## GEMM retune, attention kernels and KernelForge

**Discriminate.** Check actual graph dispatch, target shape coverage, elapsed-time share and fallback before attributing total improvement to a microbenchmark.

**First experiment.** Replay matched operator cases and a holdout, then isolate the integrated engine setting. Compare unprofiled end-to-end runs under the same load.

**Readout.** Relate validated operator speedup to active time share and shaped coverage. Retain launches with neutral or negative serving impact as evidence about the activation or integration.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `kernels-01` | Custom decode kernel overlay (sparse MLA, DSA indexer logits/top-k, MoE; sitecustomize import hooks, shape-gated, `INFERA_KERNEL_SPARSE/_INDEXER/_MOE=1`; older PD-AgentX handoffs spell them `<OWNER>_KF_*` / `LOCAL_KF_*`, which the shipped overlay does not read - confirm with its decision log lines) | kept · E | `kf-decode-overlay`, `kf-overlay-integration` |
| `kernels-02` | DCP indexer overlay (alone, and bundled with DCP sparse) | rejected · E | `kf-decode-overlay`, `kf-campaign-dcp-indexer` |
| `kernels-03` | DCP sparse MLA overlay (split-K + LSE, alone) | open (needs a same-node A/B) · E | `kf-campaign-dcp-sparse` |
| `kernels-04` | `SGLANG_OPT_USE_TOPK_V2=false` (decode) | kept · E | `topk-v2-gating` |
| `kernels-05` | `SGLANG_OPT_USE_TOPK_V2=true` (no overlay) | kept (teammate) · S | `topk-v2-gating` |
| `kernels-06` | `TOPK_FORCE_PATH=one` (aiter single-block top-k) | open · C | `topk-v2-gating` |
| `kernels-07` | v0.5.21 built-in gfx950 fused DSA indexer | kept · E | `fused-indexer` |
| `kernels-08` | Overlay fused decode indexer (rows <= 48) | neutral · E (live run llr42 -1.5 % rejected; campaign kept as a kernel result) | `fused-indexer`, `kf-campaign-fused-indexer` |
| `kernels-09` | `SGLANG_DSA_FUSE_TOPK=0` | rejected · O | `fused-indexer` |
| `kernels-10` | DSA backend TileLang -> Triton (`--dsa-prefill-backend triton --dsa-decode-backend triton`) | kept · S/E | `dsa-backend-choice` |
| `kernels-11` | aiter DSA prefill backend | rejected · S | `dsa-backend-choice` |
| `kernels-12` | aiter BF16 GEMM retune from the live log (grep "not found tuned config" -> tune -> mount into model_configs) | kept / neutral · E | `aiter-gemm-retune`, `gemm-retune-decode` |
| `kernels-13` | Prefill BF16 GEMM tuning | rejected (exact) / open (bucketed) · S/E | `aiter-gemm-retune`, `gemm-retune-prefill-bucketed` |
| `kernels-14` | MLA absorbed-bmm per-M Triton configs (Infera PR #209 (ATOM recipe analysis, second-hand)) | neutral · E | `triton-config-pitfalls` |
| `kernels-15` | `_absorb_bmm_config -> None` (drop a hand-built config) | fixed · E | `triton-config-pitfalls` |
| `kernels-16` | `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` | rejected · S | `triton-config-pitfalls`, `correctness-gates` |
| `kernels-17` | Sparse MLA when the KV pool tensor > 2 GiB (Triton slow path) | open · S | `sparse-mla-2gib` |
| `kernels-18` | MoE kernel work | info · E | `moe-kernel-roofline`, `kf-campaign-moe-mxfp4` |
| `kernels-19` | FlyDSL sparse MLA port; aiter fused DSA top-k + page-table transform; overlay update (fused-indexer build B) | open · S | `kf-decode-overlay`, `case-open-items` |

<a id="memory-budget"></a>

## GPU memory, KV budget and scratch

**Discriminate.** Separate reserved, allocated and device-free memory after graph capture. Identify which KV, communication, weights or scratch allocation owns the bytes.

**First experiment.** Alter one memory fraction, reclaim behavior, communicator allocation or precision setting. Take per-rank free-memory snapshots at the same graph and load state.

**Readout.** Check new KV tokens, stability, prealloc wait and served score together. Report a tested envelope instead of treating any observed amount of free memory as a universal threshold.

| Path ID | Source intervention | Source verdict and evidence | Evidence |
| --- | --- | --- | --- |
| `memory-budget-01` | Decode `--mem-fraction-static` (capacity is linear: ~54,700 tokens, ~2.86 GB, per 0.01) | kept (0.95) / open (0.96) · E | `decode-mem-fraction` |
| `memory-budget-02` | Teammate decode mem 0.85 -> 0.92 (3P1D TP8 decode) | neutral / kept · S | `decode-mem-fraction` |
| `memory-budget-03` | DCP decode mem 0.85 -> 0.87 | neutral · E | `decode-mem-fraction` |
| `memory-budget-04` | All-rank `torch.cuda.empty_cache()` when free < 6 GiB (every 8 decode iterations; patch) + DCP decode mem 0.88 | kept · E/S | `allocator-empty-cache` |
| `memory-budget-05` | `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` / `garbage_collection_threshold:0.9` | rejected · E | `allocator-empty-cache` |
| `memory-budget-06` | MTP off (capacity) | neutral · E | `decode-capacity-closed-doors` |
| `memory-budget-07` | DSA index-K elision under PD | info (version-dependent) · C/E | `decode-capacity-closed-doors` |
| `memory-budget-08` | Decode HiCache, FP4 KV, page size, `--max-total-tokens` | rejected · C/E | `decode-capacity-closed-doors` |
| `memory-budget-09` | ATOM-style decode memory (util 0.94 + max-num-batched-tokens 2048 + shared comm groups) | info · O | `decode-capacity-closed-doors` |
| `memory-budget-10` | Non-expert layers FP8 | open · I | `decode-capacity-closed-doors` |
| `memory-budget-11` | Guard metric: free memory after graph capture | info · E | `hsa-oor-headroom` |
| `memory-budget-12` | `HSA_NO_SCRATCH_RECLAIM` role-scoped (prefill 0, decode 1) | info · C | `hsa-oor-headroom` |
| `memory-budget-13` | Custom AR buffers (DCP decode) | info · E | `dcp-step-levers` |
