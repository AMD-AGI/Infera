# Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k

## Purpose

What this node is: the third phase of the GLM-5.2 PD-AgentX campaign (2026-10-19 .. 2026-10-22), told as a worked
example. It starts from the best same-node point of phase 2 (ofg4b = OffloaderV2 group-4 same-node run, 23,771
tok/s/chip at C48) and ends at **g3x1 = the cross-node 1P1D P4D4 run with OffloaderV2 group 3: A1 25,524 / A2 25,376
tok/s/chip at C56** (A1 = first bench on a fresh stack, A2 = second bench after flushing both legs). On the way it
(1) instrumented the KV transfer and found that each prefill DP rank used one sender worker (sharding +7.5 %, not
adopted), (2) froze a new standing rule set on 10-20 and hit, root-caused and fixed a decode memory access fault that
the rule exposed (index_share + EAGLE idle path, sglang PR #45483, closed 2026-10-27 as a duplicate of the open #45156), (3) re-measured the new-rule baseline as a
3-node band (mean 21,289 at C56 same-node) and ran one-variable rounds against it, and (4) split the identical config
across two nodes with KV over RDMA rail i <-> rail i, which gave +14-20 % over the same-node band.

Bottleneck / architecture it applies to: 1P1D PD on 8-GPU nodes with large per-request KV (agentic, ~130-140k token
ISL mean), DP-attention on both legs, a sparse-attention (DSA) model with MTP (EAGLE) on decode, prefill bounded by
device KV capacity and by KV transfer.

Transferability: **[specific]** as numbers (GLM-5.2 MXFP4, MI355X, SGLang v0.5.21-based image + local patches,
Mooncake, simulated acceptance 3.61). The *method* parts transfer: freeze a baseline rule set and measure it as a
multi-node band before judging one-variable rounds; instrument the transfer stage before tuning around it; test the
two-node placement as soon as same-node transfer dominates; keep an "isolated vs carried" ledger of every knob.

Takeaway for a new model: in this phase the largest single step (+14-20 %) came from a placement change (same-node
HIP IPC -> cross-node RDMA), not from an engine knob, and the "best config" that came out of it carries at least
eight knobs whose individual effect was never isolated. When porting, reproduce the end point first, then A/B the
un-isolated knobs (list in "Result / attribution") one at a time - they are the cheapest candidates to drop or retune.

## Tree position

- Parent handoff: `glm52-case-study` - GLM-5.2 case study: the 20.7k -> 48.2k climb.
- Child handoffs: none (leaf).
- Sub-items covered inline (no separate handoffs): the 10-20 standing rule; the new-rule baseline band and its
  one-variable same-node rounds; the cross-node bring-up and concurrency sweep; the measured path 21.0k -> 25.5k;
  the isolated-vs-carried knob ledger.
- Cross-links (edges in tree.final.json):
  - `exercised -> sender-queue-shard` (sender transfer-queue sharding found and measured here, 10-19/10-20)
  - `exercised -> index-share-maf` (decode memory access fault with index_share, root-caused and fixed here, 10-20/10-21)
  - `exercised -> shape-same-vs-cross-node` (the same-node vs cross-node comparison at C56 was made here, 10-21)
- Siblings in the case study: `case-v0521-samenode` (phase 2, before this), `case-dcp-decode-leg` (phase 4, after this;
  it keeps this node's prefill leg and swaps only the decode leg).
- Component nodes this phase also touched (not tree edges of this node, read them for the lever itself):
  `offloaderv2`, `rail-pinning`, `same-node-hip-ipc`, `hicache-host-pool`, `index-share-for-mtp`,
  `decode-max-running-graph-bs`, `decode-mem-fraction`, `concurrency-sweep`, `warm-stack-protocol`,
  `sim-acceptance-waiver`, `storage-host-limits`, `image-provenance`.

## How to run

This is a case node: "how to run" = how to redo this phase's procedure on a new model. Commands with placeholders are
in `items/command` (functions `launch_prefill`, `launch_decode`, `launch_router`, `census`, `transfer_stage`, ...).

Knobs of the end point (g3x1; copied from the rendered dryrun of the run):

| leg | knob | value |
|---|---|---|
| both | placement | prefill `<prefill-node>` GPU0-3, decode `<decode-node>` GPU0-3, 1P1D P4D4 |
| both | parallelism | `--tp-size 4 --ep-size 1 --dp-size 4 --enable-dp-attention` |
| both | DSA / KV | `--dsa-prefill-backend triton --dsa-decode-backend triton --kv-cache-dtype fp8_e4m3` |
| both | `--json-model-override-args` | `{"index_share_for_mtp_iteration":true}` (+ idlefix patch, PR #45483, closed as duplicate of #45156) |
| both | KV transport | `--disaggregation-transfer-backend mooncake`, `--disaggregation-ib-device {"0":"ionic_0","1":"ionic_1","2":"ionic_2","3":"ionic_3"}`, env `MC_TE_FILTERS=ionic_0,ionic_1,ionic_2,ionic_3`, `MC_GID_INDEX=1`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1` |
| router | DP pairing | `INFERA_PD_DP_RANK_AFFINITY=true` (harness `PD_DP_RANK_AFFINITY=1`: prefill DP i -> decode DP i, so rail i -> rail i); `--router-policy kv-aware --kv-prefill-overlap-weight 20.0 --kv-decode-overlap-weight 2.0` |
| prefill | memory | `--mem-fraction-static 0.90`, `--chunked-prefill-size 32768` (8192 per DP), `--max-running-requests 64` |
| prefill | OffloaderV2 | `--offload-group-size 3 --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` + `is_shuffled` patch (PR #45484) |
| prefill | HiCache | `--enable-hierarchical-cache --hicache-size 260 --hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first`; GTT host pools (sglang PR #42553) with env `HSA_USERPTR_FOR_PAGED_MEM=0`, `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` |
| decode | memory / batch | `--mem-fraction-static 0.95 --max-running-requests 96 --cuda-graph-max-bs-decode 64` |
| decode | MTP | `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`; env `SGLANG_SIMULATE_ACC_LEN=3.61` (correctness waived) |
| decode | custom all-reduce | ON (no `--disable-custom-all-reduce`) |
| decode | front end | `--tokenizer-worker-num 4 --detokenizer-worker-num 4` |
| prefill | local patches | transfer-queue + per-call transfer log (`LOCAL_XFER_LOG=1`, `LOCAL_XFER_SHARD=dest` = upstream behaviour), non-blocking kv_events publisher, non-final event, forward_mla_rocm absorb-cfg off (env/log-tag names of the local patch renamed here) |
| client | load | AgentX 3600 s, C56 |

Procedure (the order used here; adapt it - the steps are guidance, and the kind check is only a minimum bar, so do not
spend tokens polishing trivia):
0. **Analyze before a costly run.** A cross-node bring-up or a 3-node band costs many GPU hours. First read the stage
   histograms and logs you already have, the code path of the suspected stage, and the upstream issues/PRs (see
   `## Open directions`). Launch a run when it can tell named hypotheses apart.
1. **Instrument the transfer before tuning around it.** Add a per-call log on the sender (bytes, wall, queue wait, which
   worker) and read the sglang transfer-stage histograms (`transfer_kv` stage, kv speed, prefill queue) per bench.
   Here this showed one sender worker per prefill DP (see `sender-queue-shard`).
2. **Freeze a baseline rule set** (here the 10-20 rule: GTT HiCache PR #42553 + index_share ON + decode custom AR ON +
   tok/detok 4/4) and write it down as an overlay whose token-diff vs the previous baseline is reviewed.
3. **Run the rule for the full duration on more than one node** before tuning. Here it faulted 23-100 min into load
   (decode memory access fault); bisect by overlay knobs (index_share on/off, custom AR on/off, chunk), then root-cause
   (see `index-share-maf`). Bar used here: full A1+A2 with 0 faults (a correctness/stability bar - keep it).
4. **Measure the baseline as a band**: here 3 nodes, A1+A2 each; size it to your noise. A single-run delta inside the
   band is not a result.
5. **One-variable rounds vs the band** (a token-diff of the rendered launch commands is a cheap way to confirm only the
   variable changed). After several rounds inside the band, step back to the structural options in `## Open directions`.
6. **Placement test**: same config, prefill and decode on two nodes, GPU i -> NIC i on both legs, DP-rank affinity in
   the router, rail probe first (`items/command rail_probe`), census of the server logs (HCAs found, rdma installs,
   KV tokens per DP) before the bench.
7. **Re-sweep concurrency on the new shape** (here C56 -> C60 -> C64 on the same live stack, A3/A4).
8. **One more capacity step on the new shape** (here OffloaderV2 group 4 -> 3, prefill KV +5.2 %).

Measurement to read: AgentX score = `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip over 8 GPUs), qps,
ISL mean, TTFT p50/p90, TPOT, GPU/CPU prefix-hit, prefill `transfer_kv` stage p50/p90, prefill queue avg.

Decision rule as practised in this phase (a summary of the runs' handling, not a written policy): keep a change if it beats the band (same-node) or a replicated A1/A2 pair (cross-node) outside
run-to-run spread and the stage histograms move in the direction that explains it; a single run inside the band is
"neutral, n=1"; a change that makes the analysis harder can be rejected even with a gain (sender sharding, user decision).

## Result

Score = AgentX 3600 s tok/s/chip. All runs EAGLE 5/1/6 with simulated acceptance 3.61 - no number is a correctness
result. n = 1 per row unless stated. Nodes are anonymised as `<node-A>`, `<node-B>`, `<node-C>`, `<node-D>` (same-node runs; one label per physical node) and
`<prefill-node>` -> `<decode-node>` (cross-node). Full per-bench table with transfer histograms: `items/result/runs.csv`.

### Phase timeline

| date (UTC) | event | evidence |
|---|---|---|
| 10-19 .. 10-20 01:3x | g4tune: G4 same-node at C56; transfer instrumentation; sender sharding `mix` vs `dest` | experiment |
| 10-20 01:5x | user standing rule from now on: PR #42553 GTT HiCache + index_share ON + decode custom AR ON (+ triton DSA) | ledger |
| 10-20 02:50 .. 05:33 | decode memory access faults under the new rule (g4n2, g4n2b, g4n1, g4n4); index_share false runs clean | experiment |
| 10-20 06:10 .. 10-21 02:0x | perf parked; MAF root-caused, idlefix written (PR #45483, later closed as dup of #45156); idxf1a passes A1+A2 with 0 MAF | experiment + code read |
| 10-21 01:57 .. 19:03 | new baseline band idxf1a/b/c; same-node one-variable rounds; cross-node g4x1, g4x2, g3x1 + C60/C64 | experiment |
| 10-21 | upstream PRs opened: sglang #45483 (idlefix), #45484 (OffloaderV2 keeps `is_shuffled`) | PR |

### Sender sharding (sub-item; full node `sender-queue-shard`)

| run | change | A2 score | prefill transfer_kv avg | TTFT mean | TPOT | status |
|---|---|---|---|---|---|---|
| g4xb5 (`<node-D>`) | baseline, `LOCAL_XFER_SHARD=dest` (= upstream) | 21,262 | 9.98 s | 20.59 s | 13.3 ms | reference |
| g4xm4 (same node) | `LOCAL_XFER_SHARD=mix` (hashed room) | 22,854 (+7.5 %; A1 JSON lost) | 2.16 s | 14.83 s | 15.0 ms | rejected (user 10-20: prefill/decode interfere, harder analysis) |
| g4xm3 (another node) | `mix` | 22,495 | 2.22 s | 15.88 s | 14.4 ms | replicate, different node |

With `dest`, every prefill DP used ONE sender shard; per-DP transfer rate in the profiling phase of g4xb5 was mostly 1-4 GiB/s
(range 0.2-4.2) per 5-min window while that worker was busy ~50-100 %. (experiment; mechanism of the slow same-node copies not established)

### index_share decode MAF (sub-item; full node `index-share-maf`)

| run | config | outcome |
|---|---|---|
| g4n1 (`<node-A>`) | new rule, index_share true, chunk 32768 | A1 21,671; decode MAF ~43 min into A2 |
| g4n2 / g4n2b (`<node-D>`) | + chunk 65536 | MAF ~30 / ~36 min into A1 |
| g4n4 (`<node-D>`) | index_share true, decode custom AR off | MAF ~30 min into A1 (custom AR not required for the fault) |
| g4n3 (`<node-A>`) | index_share false | clean; A1 20,331, A2 22,045 |
| g4n3b (`<node-D>`) | index_share false | clean; A1 19,933, A2 21,044 |
| idxf1a (`<node-A>`) | index_share true + idlefix | clean A1+A2 (~170 min of bench), A2 21,814 |

Root cause (code read + ROCm debug agent + call-site guard): an eager IDLE DP-padding draft step ran under a forward
context whose attention backend was not re-initialized, so the DSA indexer ranked 2048-wide dummy rows with a previous
batch's lengths and the top-k kernel read past the row. Fix: `EagerRunner._execute_idle` also initializes the active
forward-context backend (`items/code/0001-pr45483-idlefix.patch`; PR #45483 closed as duplicate of #45156).

### New-rule baseline band and same-node one-variable rounds (C56 unless noted)

| run | node | change vs baseline | A1 | A2 (scored) | TTFT p50/p90 s (A2) | TPOT ms (A2) | transfer_kv p50/p90 s (A2) | status |
|---|---|---|---|---|---|---|---|---|
| idxf1a | `<node-A>` | baseline (10-20 rule + idlefix, G4K1 step 1, prefill 0.90, decode 0.95, max_running 96) | 20,530 | 21,814 | 13.80 / 45.12 | 12.7 | 6.18 / 19.73 | reference |
| idxf1b | `<node-B>` | same | 21,243 | 21,538 | 15.22 / 48.58 | 12.2 | 7.53 / 22.31 | reference |
| idxf1c | `<node-C>` | same | 21,291 | 20,516 | 15.27 / 46.38 | 12.3 | 7.39 / 22.60 | reference |
| **band** | 3 nodes | | | **mean 21,289** (-3.6 % / +2.5 %) | | | | n=3 |
| g4h1 | `<node-B>` | + hipxfer timing shim (LD_PRELOAD, log only) | 20,657 | 21,280 | 16.69 / 48.38 | 12.0 | 8.66 / 23.85 | neutral (inside band) |
| g4p1 | `<node-C>` | `--offload-prefetch-step 2` | 21,247 | 21,342 | 14.96 / 46.73 | 12.3 | 7.35 / 22.57 | neutral (inside band) |
| g4k1 | `<node-C>` | `--chunked-prefill-size 65536` | 21,092 | crashed ~60 min into A2 (prefill `HSA_STATUS_ERROR_OUT_OF_RESOURCES`) | | | | void; cause not established |
| g4c1 | `<node-B>` | CONC 52 | 23,048 | **23,367** (+9.8 % vs band mean) | 8.85 / 25.74 | 12.7 | 4.27 / 14.23 | best same-node, n=1 |

### Cross-node rounds (`<prefill-node>` GPU0-3 -> `<decode-node>` GPU0-3, KV over RDMA rail i <-> i)

| run | offload | C | score | qps | ISL mean | TTFT p50/p90 s | TPOT ms | transfer_kv p50/p90 s | prefill queue avg s | status |
|---|---|---|---|---|---|---|---|---|---|---|
| g4x1 A1 / A2 | G4 | 56 | 24,976 / 24,362 | 1.510 / 1.467 | 131,305 / 131,845 | 4.65 / 26.62 ; 4.55 / 28.78 | 15.7 / 15.7 | 1.08 / 1.98 ; 1.11 / 2.03 | 8.81 / 9.26 | kept |
| g4x2 A1 / A2 | G4 (replicate) | 56 | 24,398 / 24,896 | 1.521 / 1.519 | 127,327 / 130,083 | 4.51 / 26.65 ; 4.53 / 27.93 | 15.8 / 15.6 | 1.07 / 2.11 ; 1.09 / 2.07 | 8.25 / 8.65 | replicate |
| g4x2 A3 | G4 | 60 | 23,056 | 1.454 | 125,806 | 6.26 / 42.06 | 16.0 | 1.22 / 2.22 | 13.74 | below C56 |
| g4x2 A4 | G4 | 64 | 22,670 | 1.487 | 120,949 | 8.45 / 53.11 | 16.1 | 1.32 / 2.61 | 16.12 | below C56 |
| **g3x1 A1 / A2** | **G3** | 56 | **25,524 / 25,376** | 1.557 / 1.554 | 130,174 / 129,627 | 4.28 / 21.96 ; 4.53 / 27.22 | 15.9 / 15.4 | 1.06 / 1.97 ; 1.09 / 2.09 | 7.33 / 7.72 | **kept (best, n=1 bring-up)** |
| g3x1 A3 | G3 | 60 | 23,905 | 1.461 | 129,858 | 5.56 / 37.27 | 15.6 | 1.23 / 2.33 | 11.64 | below C56 |
| g3x1 A4 | G3 | 64 | 22,860 | 1.492 | 121,522 | 8.29 / 44.39 | 16.1 | 1.29 / 2.49 | 14.35 | below C56 |

Headline: g3x1 A1 25,524 vs the v0.5.19 same-node C40 fresh reference 21,032 = **+21.4 %** (fresh vs fresh; different
node, concurrency and ISL mix: ISL mean 145,279 vs 130,174, not normalised). Cross-node C56 vs the same-node band mean
21,289: +14.4 % (g4x1 A2 24,362) to +19.9 % (g3x1 A1 25,524); the cross-node ISL mean is 4-7 % lower (127-132k vs
136-141k), not normalised. G3 > G4 by 2-4 % at C56/C60 and 0.8 % at C64, one G3 bring-up only (about the G4 run-to-run
spread: 24,976 / 24,398 A1).

Capacity at g3x1 (census of the server logs): prefill KV per DP 3,092,288 tokens (G4: 2,938,752, +5.2 %), prefill
available GPU memory after pool 27.47 GB, HiCache host pool 5,787,072 tokens = 260.00 GB per rank + 59.58 GB DSA indexer
host pool per rank; decode KV per DP 2,634,048 tokens, decode `max_running_requests` 24 per DP, available 8.75 GB.

### The measured path 21.0k -> 25.5k (each row changes several things; most were never isolated)

| step | run | what changed vs the row above | score |
|---|---|---|---|
| 0 | triton 0923 | reference: v0.5.19, same-node, C40, fresh | 21,032 |
| 1 | e2g | v0.5.21 recipe: image, HiCache 450 GB, decode mem 0.95, index_share false, same-node KV over HIP IPC | A1 19,640 / A2 22,114 |
| 2 | q1 | decode max_running 96, prefill mem 0.88, C48 | 22,306 |
| 3 | pf90 | prefill mem 0.90 | 23,127 |
| 4 | ofg4b | OffloaderV2 G4 (prefill KV +15.6 %), C48 | 23,771 |
| 5 | tw90 | decode tokenizer/detokenizer 4 workers | no consistent effect (kept as a rule) |
| 6 | idxf1a/b/c | new rule (GTT HiCache 260, index_share true + idlefix, custom AR on), C56, same-node | A2 mean 21,289 |
| 6' | g4c1 | same, C52 | A1 23,048 / A2 23,367 |
| 7 | g4x1, g4x2 | cross-node RDMA, C56 | A1 24,976 / 24,398 |
| 8 | g3x1 | OffloaderV2 G3 | A1 25,524 / A2 25,376 |

### Attribution: isolated vs carried

| knob in the end point | evidence of its own effect | class |
|---|---|---|
| cross-node placement (RDMA rail i <-> i) | same config both placements at C56, replicated (g4x1, g4x2 vs 3-node band) | isolated (with ISL confound) |
| OffloaderV2 G3 vs G4 | g3x1 vs g4x1/g4x2, one G3 run | weakly isolated (margin ~ spread) |
| C56 (cross-node) | C60/C64 lower for G4 and G3 on the same live stack | isolated (warm A3/A4 vs A1/A2) |
| prefill mem 0.90 | pf90 23,127 vs q1 22,306 (phase 2) | isolated in phase 2 |
| decode max_running 96 + decode mem 0.95 | bundled in q1 | not isolated |
| decode custom AR on | part of the 10-20 rule | not isolated |
| tokenizer/detokenizer 4/4 | tw90: no consistent effect | carried by rule |
| index_share true (+ idlefix) | g4n3 (false) A2 22,045 vs idxf1a (true) 21,814 on the same node, n=1 each (1.0 %, not a performance claim); g4n3 sits on the same matched-load per-step TPOT curve | not shown to help |
| GTT HiCache 260 GB | did not shorten transfer | not shown to help |
| v0.5.19 -> v0.5.21 upgrade | fresh 19,640 vs 21,032, bundled with transport and index_share | not isolated |
| offload prefetch step 2 | 21,342 = band | neutral (rejected) |
| chunk 65536 | A1 = band, A2 crashed | void |

## Environment

- Hardware: 2 x 8-GPU AMD MI355X nodes (`<prefill-node>`, `<decode-node>`), 4 GPUs used on each; 2751 GB host RAM per
  node; 8 x ionic (Pensando) RDMA NICs per node, rails physically isolated (ionic_i reaches only ionic_i), plus one
  mlx5 NIC; same-node rounds on four other nodes of the same type (`<node-A>` .. `<node-D>`), prefill
  GPU0-3 / decode GPU4-7.
- Kernel 6.8.0-107-generic, amdgpu 6.14.14 (prefill/decode nodes and one same-node node).
- `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches): sglang 0.5.21.dev upstream 11b1fb21de + local diff,
  Mooncake faae8dd4 + Mooncake PR #4340 port; sglang PR #42553 host-pool file mounted; idlefix (PR #45483, closed as duplicate of #45156) and
  OffloaderV2 `is_shuffled` (PR #45484) mounted as files.
- Model `${MODEL_DIR}` = GLM-5.2-MXFP4 (256 experts).
- Bench: AgentX, 3600 s per bench, 10 warm-up requests per lane, client on the prefill node; A1 fresh, `POST /flush_cache`
  on both legs, A2 scored; A3/A4 = further warm benches at higher concurrency on the same stack.
- Details: `items/env/environment.md`.

## Watch out

- Simulated acceptance (3.61) waives correctness by construction; none of these scores is a correctness result. The same
  stack's decode custom all-reduce was known (09-18) to corrupt the speculative path with real acceptance.
- g3x1 is one bring-up. Its margin over G4 (2-4 %) is about the G4 replicate spread; quote it as "G3 >= G4, n=1".
- The +14-20 % cross-node gain is compared at different ISL means (cross-node 4-7 % lower) - not normalised.
- The same-node baseline is a 3-node band with -3.6 / +2.5 % spread, and one node's A2 was below its own A1. Single
  same-node runs inside that band (prefetch step 2, the shim) are not results.
- Cross-node TPOT 15.4-15.9 ms vs same-node 12.2-12.7 ms is load, not a slower step (matched-load binning analysis of
  g4x1 vs the same-node runs): binned by the busiest DP rank's
  running requests the per-step cost matches; cross-node decodes more requests at once (4-DP running 23 vs 15).
- Concurrency peak moved with the shape: same-node C52 beat C56 by +9.8 %, cross-node C56 beat C60/C64. Re-sweep after a
  shape change.
- index_share=true without the idlefix faults 23-100 min into load; a 30-min smoke does not catch it.
- OffloaderV2 without the `is_shuffled` patch drops the preshuffled-weight tag on offloaded MoE layers (code read:
  `.to("cuda")` returns a tensor without Python attributes); the effect on output or speed was not measured here.
- `MC_DISABLE_HIP_TRANSPORT=1` was in the rendered env of ALL rounds, including the same-node rounds whose KV went over
  HIP (selected by `MC_TE_FILTERS` naming no RDMA device); it did not decide the transport here. Whether this Mooncake
  build reads that variable was not checked.
- Rails are isolated: pin GPU i -> ionic_i on both legs and keep DP-rank affinity in the router; auto NIC choice made
  GPUs unreachable in an earlier cross-node bring-up.
- A docker load on a new node can re-ID the image; a harness that keys the JIT cache by image ID then runs cold (a partial
  cache once caused a PD warm-up hang). A node lost days to a full disk; keep run output on shared storage and check `/`.
- Several knobs of the end point were never isolated (table above). Treat them as hypotheses when porting.
- Open: why same-node HIP copies run ~4.9 GiB/s per copy on the GPU (idle microbench 57-63 GB/s); cost of the eager draft step forced on every newly admitted (seedless) PD request; why chunk 65536
  crashed in A2.

## Open directions

GLM-5.2 numbers here are priors, not rules; reserve some budget for exploratory runs.
- **Not tried / not isolated** (tune p4p4 section 5): same-node C56 with RDMA transport (`MC_TE_FILTERS=ionic_0..3`)
  vs HIP IPC (tests the placement gain without a second node); index_share true vs false at matched load cross-node; G3
  same-node and a second G3 cross-node bring-up; cross-node C52. Carried, never isolated: decode max_running 96 + mem
  0.95, custom AR, tok/detok 4/4, GTT HiCache 260 (an assumption), the v0.5.19 -> v0.5.21 upgrade. Void/neutral:
  chunk 65536 (A2 crash, cause open), prefetch step 2 (inside band). Unmeasured: cost of the eager draft step on every
  seedless PD request; why same-node HIP copies run at ~5-6 GiB/s (SDMA vs blit, HiCache/offload contention untested).
- **Could flip on another model/hardware** (inference): the +14-20 % depends on same-node KV being slow (HIP IPC here);
  with a fast same-node path or a slow/shared NIC the placement gain may vanish. The C56 peak and G3 > G4 are tied to
  this ISL mix (~130k) and per-DP KV; G3 > G4 is inside spread.
- **If this lever stalls - structural options**: above C56 the prefill side (queue 7 -> 14-16 s, GPU hit falls) moved,
  not transfer: `prefill-pp4-tp1` (PP4 prefill, queue p90 13.7-15.9 s -> 0.14 s), `shape-4plus4-pp4-dpa4` (37-48k),
  `shape-pd-ratio-instances` (P:D > 1, DEP decode untested), `decode-dpa-vs-dcp` / `case-dcp-decode-leg`,
  `context-resend-decode-radix`, `prefill-kv-capacity` (G2 KV +32.9 %).
- **Cheap analysis before a GPU run**: read the sender path (`srt/disaggregation/mooncake/conn.py`:
  `MooncakeKVManager.add_transfer_request`, `transfer_worker`, `batch_transfer_sync`), the offloader
  (`srt/utils/offloader.py`, `_CpuParamOffloader.create_device_tensor`) and `EagerRunner._execute_idle` with LSP/serena;
  search upstream sglang/Mooncake (`gh search prs/issues`) - GLM-5.2 examples: sglang #42553, #45483 / #45156, #45484,
  Mooncake #4340. Read the per-bench `transfer_kv` p50/p90, prefill queue avg, GPU prefix hit and a per-call sender log
  (worker, bytes, wait). If transfer is already ~1 s and the queue dominates, a placement/transport run is unnecessary;
  if one sender worker or the HIP copy rate dominates `transfer_kv`, the placement A/B is decisive.

## Mechanism (evidenced)

- Transfer stage (experiment, prefill per-call log over 1 h of A1): cross-node RDMA 20.1 GiB/s per Mooncake call, queue
  wait 0.34 s; same-node HIP 2.62 GiB/s, 5.43 s. transfer_kv p50 ~1.1 s vs ~7.5 s at the same C56 config; TTFT p50
  ~15 s -> ~4.5 s.
- Above C56 cross-node, transfer_kv p50 grows only ~1.1 -> 1.2-1.3 s while prefill queue avg goes 7.3-9.3 s (C56) ->
  11.6-13.7 s (C60) -> 14.4-16.1 s (C64) and GPU prefix hit 0.85-0.91 (C56) -> 0.81-0.84 (C60) -> 0.75-0.81 (C64)
  (experiment; G3 and G4 rows of `items/result/runs.csv`). Which of these limits throughput is not established.
- Rail probe (experiment): both ends pinned to ionic_k, every GPU reaches the peer; local-NUMA GPUs ~38.3-38.6 GB/s,
  cross-NUMA 27.5-29.6 GB/s, CPU-DRAM rdma 8.3-11.8 GB/s.
- Same-node HIP path (hipxfer shim, g4h1 run, 25,977 clean batches; batches whose copy count overflowed the shim's timing
  table excluded): 12,877 GiB, wall 22,522 s (0.57 GiB/s), sync wait 19,457 s, GPU span 14,549 s; batches > 1 GB:
  wall/GPU-span median 1.00 (p90 1.25), per-copy GPU rate median 4.89 GiB/s. Cause of the low per-copy rate not measured.
- Hypothesis, untested: faster transfer -> fewer requests waiting for KV -> bigger decode batches -> higher TPOT and
  higher throughput.

## Sub-items

### The 10-20 standing rule
Every experiment from 2026-10-20 used: sglang PR #42553 (HiCache host pools from one exact-size `hipHostMalloc` GTT
allocation instead of `hipHostRegister`; prefill-only env `HSA_USERPTR_FOR_PAGED_MEM=0`), `index_share_for_mtp_iteration`
true, decode custom all-reduce on, triton DSA both legs, decode tokenizer/detokenizer 4/4, `LOCAL_XFER_SHARD=dest`.
HiCache was cut 450 -> 260 GB/rank because all 4 prefill ranks' host pools (KV + DSA indexer pool = 0.229 x KV) must fit
in GTT (`mem_info_gtt_total` 1477 GB per GPU on the node read); 450 GB/rank needs ~2212 GB and the PR raises at startup.
260 was an assumption (largest with margin for offload pins). The overlay refuses a size whose need exceeds 95 % of GTT
(`items/command gtt_guard`). Lesson: when pinned host pools come from a bounded aperture, budget every host pool per GPU
(KV + auxiliary pools + offloaded weights) before sizing.

### Cross-node bring-up checklist (what made it work first time)
Rail probe per rail in both directions; GPU i -> ionic_i map on both legs; `MC_TE_FILTERS` the same four rails;
DP-rank affinity; census of each leg's log: 4 x `Found 1 HCAs`, 4 rdma installs, 0 `hipIpc failed`, 0 OOM/Traceback;
image ID per node; JIT cache seeded under the local image ID; node disk < 92 % with a watcher stopping at 95 %.

### Isolated-vs-carried ledger
See "Attribution" above. Keep it per knob; it is the input of the next phase's A/B list.

## Sources

- handoff "tune p4p4" (2026-10-22): sections 1-6 (current best, what changed, measured path, evidence, next steps, traps)
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): README headline, notes sections 1-7, REPRODUCE sections 1-5,
  results/summary.tsv, rounds g3x1 census, rendered dryrun of g3x1, config overlays (xnode, g4new, idlefix),
  patches README + 0001/0002, xnode TPOT analysis
- pack-up v0521-g4tune-xfer (2026-10-20): README result table
- pack-up v0521-idxshare-maf-fix (2026-10-21): README evidence table and root-cause chain; ledger entries 2026-10-20
- pack-up v0521-offloaderv2 (2026-10-15) and v0521-offloaderv2-highconc (2026-10-15): G4 KV +15.6 %, ofg4b 23,771

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/0001-pr45483-idlefix.patch` (unreleased historical overlay, diff or raw log).
- `items/code/0002-pr45484-offloader-is-shuffled.patch` (unreleased historical overlay, diff or raw log).
