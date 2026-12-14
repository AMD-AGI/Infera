# Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps

## Purpose

This is the first phase of the GLM-5.2 case study: how the PD-disaggregated AgentX campaign was brought up on
SGLang v0.5.19 (ROCm, MI355X, Mooncake RDMA), what the very first reference number was, and what the first week of
work found. It is a worked example of a **bring-up phase**, not a list of transferable gains.

What happened, in order:

1. **Transfer had to be made to work first.** On a rail-isolated RDMA fabric, Mooncake KV transfer failed on half the
   GPUs until each GPU was pinned to its own NIC on both ends and the router was forced to pair prefill DP rank i with
   decode DP rank i (`rail-pinning`).
2. **The starting point**: 1P1D P4D4 (TP4/DP4 with DP attention on both legs, decode EAGLE 5/1/6) reached
   **20,711 tok/s/chip at C40** (run "C40" = "full config minus 2 unported items") under simulated MTP acceptance
   (`SGLANG_SIMULATE_ACC_LEN=3.61`) with decode custom all-reduce ON. This is the number the whole campaign is
   measured against (20.7k -> 48.2k).
3. **That configuration decoded garbage under real acceptance.** A five-round single-variable bisect (R03-R07) showed
   decode custom all-reduce corrupts the EAGLE path on TP4/DP4 with IndexShare off; `--disable-custom-all-reduce` on
   the decode leg fixed text and acceptance (`custom-ar-garble`).
4. **The first real-acceptance AgentX run** ("T1", C40 fast, a *different* config: HiCache off, BS 64, 1200 s) gave
   **12,157 tok/s/chip**. It must not be chained against the 20,711: the configs differ in many variables and one
   is simulated, the other real.
5. **Concurrency sweeps collapsed past the knee**: P4D4 sweep (arm "t2f") 19,799 at C40 then 14,676 / 8,764 /
   3,028 at C56 / C72 / C96; P8D8 sweep 19,513 at C80, 19,014 at C112, then a cliff (12,555 at C144)
   (`concurrency-sweep`).
6. **Workarounds for a DSA indexer memory fault** (`index_share_for_mtp_iteration=false`, kept; `SGLANG_DSA_FUSE_TOPK=0`,
   rejected) and a cost A/B of the custom-AR workaround (+0.65 % at C40, -4.2 % at C56).
7. **Same-node P4D4** (both legs on one 8-GPU node) was brought up when machines got scarce (10,286 fast/HiCache off,
   a bring-up milestone), then reached **21,032 tok/s/chip** at C40 full with triton DSA + index_share ON + prefill
   HiCache (three variables changed together).
8. A **synthetic 8-expert model** measured how much KV a rank could hold if MoE weights shrank (3.99M KV tokens per
   prefill rank, vs ~2.28M historical, not a controlled A/B).

Transferability: **[specific]** for the numbers; the process lessons are model-agnostic:

- Make transfer work and verify it per GPU before measuring anything (cheap contradicting evidence beats "dead
  hardware" readings).
- Record the first baseline with its full config delta and its correctness status attached. A simulated-acceptance
  number and a real-acceptance number are different measurements; never chain a speedup across them.
- A config that is fast under simulated acceptance may be wrong; run a real-acceptance coherence probe on every new
  parallel shape (custom all-reduce on/off and MTP on/off are the first two bisect axes).
- Sweep concurrency from below the knee and bracket the peak; past saturation the drop is a cliff and ITL improves.
- Separate a known-working regression config from the aspirational full-feature config.

Takeaway for a new model: spend phase 1 on (a) a transfer preflight per GPU/rail, (b) a real-acceptance correctness
gate per shape, (c) a single-variable cost A/B for every correctness workaround, (d) a concurrency sweep that brackets
the peak. Only then start stacking throughput levers.

## Tree position

- Parent handoff: `glm52-case-study` (GLM-5.2 case study: the 20.7k -> 48.2k climb).
- Ancestors: `glm52-case-study` -> `root`.
- Child handoffs: none.
- Sub-items covered inline: none declared in the tree; this handoff covers inline all 33 atoms of the phase (sections
  "Result" and "Sub-items": starting point, same-rail transfer, router DP-rank affinity, MC_GID_INDEX, custom-AR
  garble bisect, NextN fusion fix, real-acceptance T1, IndexShare / fused top-k fault mitigations, triton DSA backend,
  JIT grouped-topk, HiCache observations, PR #37152 provenance, P4D4 and P8D8 sweeps, P8D8-vs-P4D4, same-node shape,
  same-node rail map, per-role JIT cache, start gate, same-node triton + index_share run, synthetic 8-expert model).
- Cross-links (edges from tree.final.json):
  - `exercised -> rail-pinning` (same-rail NIC pinning was first found and fixed in this phase).
  - `exercised -> custom-ar-garble` (the R03-R07 bisect is this phase's work).
  - `exercised -> concurrency-sweep` (the P4D4 and P8D8 sweeps are the first collapse-past-the-knee evidence).
- See also (related nodes, not tree edges): `router-dp-rank-affinity`, `cross-rank-fix`, `index-share-for-mtp`,
  `index-share-maf`, `dsa-backend-choice`, `same-node-hip-ipc`, `shape-same-vs-cross-node`, `shape-tp-width`,
  `saturation-signatures`, `sim-acceptance-waiver`, `correctness-gates`, `capacity-probe-truncation`; next phase:
  `case-v0521-samenode`.

## How to run

This is a case node; "how to run" = how to reproduce the phase-1 procedure on a new model. `items/command` has the
engine flags of the reference arm (t2f) with placeholders, the transfer preflight, the coherence probe, and the
sweep loop. The steps below are guidance and a minimum bar, not a checklist to polish; adapt them to the new model.

Phase-1 procedure (suggested order):

0. **Analyze before spending GPU hours.** Do the cheap analysis in `## Open directions` (code paths, upstream
   issues/PRs, startup logs and metrics) and name the hypotheses a run would discriminate; skip runs whose outcome the
   analysis already settles. Keep some budget for an exploratory structural run.
1. **Pick GPUs and NICs.** Pick GPUs whose own NICs are healthy on both nodes (here GPUs 2-5 of each node, chosen to
   avoid a GPU held by a foreign pod and a dead NIC on one node; note this quad spans both NUMA domains, GPUs 2-3 on
   NUMA0 and 4-5 on NUMA1, each GPU using its own NUMA-local NIC). Read the GPU <-> NIC <-> rail map from the GIDs
   (rail id = 2nd hextet of the GID, not the NIC index order).
2. **Pin transfer, both halves** (`rail-pinning`):
   - per-GPU JSON map for `--disaggregation-ib-device`, keys = container-local device index:
     `RDMA_DEVICE='{"0":"ionic_2","1":"ionic_3","2":"ionic_4","3":"ionic_5"}'` (assign with an explicit `if [[ -z ...]]`,
     not `${VAR:=...}`: a bare `}` inside the expansion truncates the JSON);
   - `MC_TE_FILTERS=ionic_2,ionic_3,ionic_4,ionic_5` set explicitly (it defaulted to `$RDMA_DEVICE`, which would hand a
     JSON blob to the transport engine);
   - `MC_GID_INDEX=1` on IPv6-only rails (index 0 is link-local `fe80::` and cannot route);
   - router `PD_DP_RANK_AFFINITY=1` (-> `INFERA_PD_DP_RANK_AFFINITY=true`; the router's clap flag accepts only
     `true`/`false`), so prefill DP rank i hands off to decode DP rank i and the router returns 503 instead of crossing.
   - Verify per GPU before launching the engine: Mooncake WRITE byte-verified, both directions, per rail; then in the
     engine logs `grep "RDMA device:"` should show four distinct NICs per worker with matching rail ids on both nodes
     (a mismatch means KV transfer will fail or cross rails).
3. **Bring up the reference shape**: 1P1D, TP4/DP4 + `--enable-dp-attention` on both legs, decode EAGLE
   `--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`, `--mem-fraction-static
   0.85`, `--chunked-prefill-size 32768`, `--kv-cache-dtype fp8_e4m3`, max-running and graph max bs 128 (full) or 64
   (validated base), prefill HiCache ratio 1.5 write_through (full) or off (base).
4. **Correctness gate with real acceptance** (simulation off): 8-16 identical temperature-0 requests ("What is 2+2?"
   and an exact-echo nonce), read `spec_accept_length` per DP rank from `/server_info` (bar >= 2.0 was used). If
   garbled: MTP off first (splits target vs speculative path), then custom AR off, then AITER AR fusion off, one
   variable per round (`custom-ar-garble`, `garble-bisect-method`).
5. **Price correctness workarounds** that look expensive with a same-stack single-variable A/B, ideally at two
   concurrencies (t2f vs t2e).
6. **Concurrency sweep** in full mode (3600 s, warmup 10/lane) from below the expected knee; useful outputs are
   tok/s/chip, TTFT mean/p90, completed requests, server GPU cache hit, KV usage. ITL is not a capacity signal.
7. **Decision rule** used: a point is a usable operating point when throughput is on the flat part and TTFT has
   not exploded; a knob was kept on a single-variable A/B on the same stack; numbers from different acceptance
   modes are not comparable (a correctness point, keep it). If several one-knob changes land inside the noise band,
   switch to a structural option from `## Open directions` rather than grinding.

## Result

All throughput numbers are AgentX tok/s/chip over all P+D GPUs (8 for P4D4, 16 for P8D8), simulated acceptance 3.61
unless marked "real". Single run per row; no replicates in this phase. Run-to-run noise was not measured in phase 1;
later phases measured the closed-loop mix varying > 3 % between runs, so treat differences below ~3 % as noise.

### Anchor runs

| label | date | shape / config | conc | mode | acceptance | tok/s/chip | key latency | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| C32 (validated config.sh) | 09-18 | cross-node P4D4, HiCache off, BS 64, IndexShare workaround kept, JIT grouped-topk off, custom AR on | 32 | 1200 s, warmup 1/lane | simulated | 12,448.1 | TTFT p50 5.57 s, ITL p50 11.15 ms, P90 ITL 13.48 ms | info | experiment |
| **C40 = starting point** | 09-18 | cross-node P4D4, config.full minus 2 (tilelang DSA instead of flydsl; sgl-kernel top-k instead of aiter), HiCache 1.5, BS 128, JIT grouped-topk on, IndexShare workaround removed, custom AR on | 40 | 3600 s, warmup 10/lane | simulated | **20,711.1** | TTFT p50 3.97 s, ITL p50 12.38 ms, P90 ITL 15.79 ms, P90 interactivity 63.33 | reference | experiment |
| T1 (first correct run) | 09-18 | cross-node P4D4, config.sh base (HiCache off, BS 64, IndexShare workaround on), decode `--disable-custom-all-reduce` | 40 | fast 1229 s | **real** (accept len min 2.15, mean 2.5868) | 12,157 | TTFT p50 8.73 s / mean 23.97 s, ITL mean 16.4 ms | info (not comparable to C40) | experiment |
| t2f (P4D4 sweep arm) | 09-19 | C40 config + decode custom AR off + IndexShare off, base image (stock HiCache kernels) | 40 | 3600 s | simulated | 19,799 | TTFT mean 7.41 s / p50 4.17 s, ITL mean 13.58 ms | reference for phase | experiment |
| P8D8 c080 | 09-19 | cross-node P8D8 TP8/DP8 DPA both legs, max-running/graph bs 256, IndexShare off, custom AR on | 80 | 3600 s | simulated | 19,513 | TTFT p50 5.69 s, ITL p50 14.89 ms | info | experiment |
| same-node fast | 09-22 | same-node P4D4 (prefill GPU 0-3, decode GPU 4-7), tilelang, IndexShare off, custom AR off, HiCache off | 40 | fast 1227 s, warmup 1/lane | simulated | 10,286 | TTFT p50 15.03 s, server GPU cache hit 87.7 % | bring-up milestone | experiment |
| same-node triton + IndexShare | 09-23 | same-node P4D4, triton DSA, `index_share_for_mtp_iteration=true`, prefill HiCache 1.5, custom AR off | 40 | 3600 s, warmup 10/lane | simulated | **21,032** (+6.2 % vs t2f) | TTFT p50 3.60 s / p95 20.10 s (-25 % vs t2f), ITL p50 13.3 ms, cache hit 94.22 % | kept (bundled) | experiment |

Why C32 -> C40 is not a concurrency effect: six things changed between them (concurrency, HiCache, max-running/graph
bs, JIT grouped-topk, IndexShare workaround, warmup and duration). Why 20,711 vs 12,157 is not "the cost of
correctness": different base config (HiCache, BS, IndexShare), fast vs full mode, and in T1 40.95 % of requested
output tokens were never produced (cause undetermined), so its output-derived numbers are not comparable either.

### Correctness: decode custom all-reduce garbles MTP (09-18, `custom-ar-garble`)

Shape: P4D4 TP4/DP4 DPA, EAGLE 5/1/6, IndexShare off, real acceptance, 8-16 identical temperature-0 requests.

| round | custom AR | AITER AR fusion | NextN fusion fix | MTP | coherent | spec_accept_length per rank | verdict |
|---|---|---|---|---|---|---|---|
| R03 | on | on | in | EAGLE | 0/16 | 1.00 / 1.00 / 2.81 / 1.00 | FAIL |
| R04 | on | on | in | off | 16/16 | n/a | PASS |
| R05 | off | on | in | EAGLE | 8/8 | 2.89 / 3.05 / 2.87 / 2.86 | PASS |
| R06 | off | on | out | EAGLE | 8/8 | 2.80 / 2.81 / 2.55 / 2.63 | PASS |
| R07 | on | off | in | EAGLE | 0/16 | 2.51 / 3.65 / 1.00 / 1.00 | FAIL |

Custom AR is the discriminator in every row; AITER AR fusion is neither necessary nor sufficient; there is no
narrower knob on this axis. Mechanism **not established** (hypothesis only: size-gated branching in
`custom_all_reduce.py` driven at message sizes only speculative decoding produces). Conditional: all rounds were
TP4/DP4 with IndexShare off; a parallel TP8/DP8 session (second-hand, another session's run on the same image)
with IndexShare ON and custom AR ON was coherent 16/16 at real accept 4.69 over ~26 min (two variables differ). Later phases root-caused a custom-AR capture bug in aggregated serving (teammate,
see `custom-ar-garble`) and ran decode custom AR ON again.

### Workaround cost A/Bs

| change | reference | value | delta | conc | status | evidence |
|---|---|---|---|---|---|---|
| decode `--disable-custom-all-reduce` (t2f) vs custom AR on (t2e) | t2e 157,362 total tok/s (19,670/chip) | t2f 158,390 (19,799/chip) | +0.65 % | 40 | kept (correctness) | experiment, single run each |
| same | t2e 122,579 (15,322/chip) | t2f 117,407 (14,676/chip) | -4.2 % | 56 | kept | experiment (C56 already saturated) |
| `index_share_for_mtp_iteration=false` + fused top-k on (P8D8) | IndexShare on + `SGLANG_DSA_FUSE_TOPK=0`: 19,575 | 19,513 | -0.3 % (bounds, two settings differ) | 80 | kept (fault mitigation) | experiment |
| `SGLANG_DSA_FUSE_TOPK=0` | fused p50 TPOT 7.94 ms | unfused 23.16 ms | +192 % (2.92x) | PR table, TP2 | rejected | official source (PR #36714 table, MI355X, GLM-5.2-MXFP4, 1P1D TP2) |

### Concurrency sweeps (`concurrency-sweep`)

P4D4 t2f (one deployment, prefix cache persists across points):

| conc | total tok/s | tok/s/chip | delta vs C40 | TTFT mean / p50 (s) | ITL mean (ms) | server GPU cache hit | KV GPU usage | req profiled |
|---|---|---|---|---|---|---|---|---|
| 40 | 158,390 | 19,799 | ref | 7.41 / 4.17 | 13.58 | 93.9 % | 0.98 | 4,025 |
| 56 | 117,407 | 14,676 | -25.9 % | 38.74 / 17.64 | 13.77 | 65.0 % | 1.0 | 3,205 |
| 72 | 70,111 | 8,764 | -55.7 % | 124.52 / 85.21 | 12.10 | 27.3 % | 1.0 | 1,996 |
| 96 | 24,225 | 3,028 | -84.7 % | 418.61 / 44.67 | 11.08 | 11.5 % | 1.0 | 808 |
| 128 | not obtained | | | | | | | (two non-GPU failures: NFS full, Mooncake KV-transfer wedge) |

P8D8 (TP8/DP8 both legs, 16 GPUs, 13 h 33 m fault-free with IndexShare off):

| conc | tok/s/chip | delta vs previous | TTFT p50 / p90 (s) | ITL p50 (ms) | interactivity p50 | profiled | errors dropped |
|---|---|---|---|---|---|---|---|
| 80 | 19,513 | ref | 5.69 / 22.1 | 14.89 | 67.2 | 9,483 | 3 |
| 112 | 19,014 | -2.6 % | 11.30 / 64.5 | 15.92 | 62.8 | 9,536 | 5 |
| 144 | 12,555 | -34 % | 52.45 / 209.3 | 14.40 | 69.4 | 6,862 | 32 |
| 192 | 7,409 | -41 % | 132.82 / 443.8 | 11.23 | 89.0 | 4,339 | 185 |
| 256 | 5,329 | -28 % | 159.51 / 510.1 | 10.18 | 98.2 | 3,659 | 487 |

Read: P4D4 peaked at the lowest measured point (C40); P8D8 was flat 80 -> 112 then fell off a cliff, and its peak is
at or below C80 (not bracketed). In both, ITL and interactivity *improve* as throughput collapses (survivors decode in
small batches); KV GPU usage pinned at 1.0 from C56 on P4D4. The packs attribute the P4D4 collapse to KV-capacity /
queueing saturation (ITL falls, so not compute bound) and the P8D8 end state to queueing collapse, not OOM.
P8D8 C80 per chip (19,513) did not beat P4D4 C40 (19,799 / 20,711) at matched load (5 lanes per GPU); this is not a
controlled A/B (different images, nodes, max-running, IndexShare and custom-AR settings).

## Environment

- Hardware: 2 nodes x 8 AMD Instinct MI355X (288 GiB HBM each), 2-socket EPYC host, 8 x 400 Gb/s RoCE NICs per node
  (one per GPU, NUMA-local: GPUs 0-3 / NICs 0-3 on NUMA0, 4-7 on NUMA1), rails IPv6-only and physically isolated
  (NIC_k reaches only NIC_k). Cross-node runs used 4 GPUs per node (devices 2-5); P8D8 used all 8 on two other nodes;
  same-node runs used one 8-GPU node (prefill 0-3, decode 4-7).
- Software: `${IMAGE}` (SGLang v0.5.19-based ROCm image + local patches): base `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917`,
  in-image sglang `0.5.19.dev20260917+ga9fb1c3238` plus the repo's DSA patch set, aiter git `4ad998328`; a later
  layer added the NextN shared-experts fusion fix (fork commit `4350d37c5b`) and sglang PR #37152 (OPEN upstream).
  ROCm 7.2.0 base, amdgpu driver 6.14.14, Ubuntu 24.04, kernel 6.8. Mooncake transfer engine as shipped in the base.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), fp8_e4m3 KV cache, DSA sparse attention + MTP (NextN) draft.
- Workload: AgentX (InferenceX agentic trace, closed loop), full mode 3600 s + warmup 10/lane, or fast mode 1200 s +
  warmup 1/lane.
- Details and placeholders: `items/env/environment.md`.

## Watch out

- **Simulated acceptance != correctness.** Every throughput number in this phase except T1 used
  `SGLANG_SIMULATE_ACC_LEN=3.61` (forces the accept count; text is garbled by construction). The 20,711 starting
  point was additionally taken with decode custom all-reduce ON, the configuration later shown to garble under real
  acceptance. The acceptance gauge (~3.6) reports the forced value.
- **Do not chain 20,711 (simulated, full config, AR on) with 12,157 (real, base config, fast, AR off).** And T1's
  output-derived numbers are distorted by a 40.95 % output-token deficit of undetermined cause (EOS conciseness vs an
  early-termination bug in the corrected MTP path; the separating `DECODE_MTP=0` run was not done).
- **C32 -> C40 is six variables, not a sweep**; the TTFT improvement cannot be attributed to HiCache or anything else.
- **Single runs everywhere**; no replicate in phase 1. The same-node 21,032 bundles three variables (co-location,
  triton DSA, IndexShare ON); the pack's decomposition (co-location ~-5.6 %, triton + IndexShare ~+12.5 %) uses a
  self-computed partial (89 %) window and is approximate; triton DSA execution is inference from process
  observables. IndexShare stability was not tested by that run (ended before the ~1 h 26 m fault point seen at P8D8).
- **IndexShare ON had an unfixed DSA indexer GPU memory access fault on this stack** (4 faults in 5 TP4 runs at
  32 / 39 / 54 / 71 min; one at TP8 at 1 h 26 m in a parallel session of ours (P8D8 TP8/DP8, same image and cluster; experiment); upstream #39517 /
  #37648 are the closest open issues, same fault class but not the same log signature);
  `index_share_for_mtp_iteration=false` stopped it (0 faults in ~11.5 h accumulated across own TP4 runs and the
  parallel session's TP8 run). Correlational; no faulting kernel identified. Root cause and fix came in a later phase (`index-share-maf`).
- **`SGLANG_DSA_FUSE_TOPK=0` is not a cheap workaround on ROCm** (2.92x TPOT per upstream table); and the prediction
  that it caused garbling was tested and disproved.
- **Dropped records are a signal**: C40 dropped 3 `InvalidInferenceResultError` (C32: 0), same-node runs 2 and 4;
  never analysed per request. Candidates: IndexShare removal, custom AR, simulated acceptance. Open.
- **A patch in the image is not a patch on the executed path**: PR #37152 was inert in T1 (HiCache off) and absent in
  T2 (base image); a stale config comment claimed otherwise. Grep markers inside the running container.
- **Requested "optimizations" can be no-ops**: `SGLANG_OPT_USE_TOPK_V2=false` was already the default.
- **Same-node pitfalls**: one host breaks harness uniqueness checks, SGLang derives a port block from `--port`
  (legs need a port stride, 256 used), concurrent RCCL init of two legs kills one leg (`hipIpcGetMemHandle failed`);
  a `/health` start gate fired but decode still died twice (N=2; manual retry 9 / 17 min later worked; threshold vs
  race not distinguished). Same-node KV goes over HIP IPC, not RDMA, so the NIC map there is inert.
- **Shell traps cost cycles**: a bare `}` inside `${VAR:=...}` truncates JSON; `${X:-default}` treats an empty value
  as unset, so clearing a variable *before* sourcing a config that uses `:-` does nothing.
- **Monitoring blind spot**: an on-disk log follower died in an NFS-full event and reported `faults=0` from a dead file
  for ~90 min; scan `docker logs` directly. `grep -c "Decode batch"` over `--tail 300` read 0 because the tail was all
  `/metrics` polling.
- Full trap list: `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors for a new model, not rules. Not tried or not isolated in phase 1:
- Custom-AR garble mechanism (only a hypothesis about size-gated branching); decode custom AR vs IndexShare and TP8
  never crossed in one controlled run; later stacks ran custom AR ON again (`custom-ar-garble`).
- T1's 40.95 % output-token deficit (the `DECODE_MTP=0` separating run was not done); dropped
  `InvalidInferenceResultError` records never analysed per request.
- Triton DSA, JIT grouped-topk, PR #37152 HiCache widening, role-scoped `HSA_NO_SCRATCH_RECLAIM`: never single-variable
  A/B'd; whether the saturated HiCache host pool thrashes is unknown. Neither sweep bracketed its peak (P4D4 below C40,
  P8D8 at or below C80); no replicates, noise band unmeasured.
- Could flip on another model/hardware (inference): custom AR may be safe on another shape (TP8/DP8 IndexShare-ON was
  coherent, second-hand); the fused top-k penalty is 2.92x on MI355X but ~3 % on H20 (#31477); rail pinning and
  `MC_GID_INDEX=1` only matter on isolated IPv6-only rails; same-node vs cross-node depends on the KV path.
- If sweeps and one-knob changes stall in the noise band, step back: re-localize the binding stage
  (`bottleneck-localization`, `saturation-signatures`) and weigh structural options: P:D ratio / instance count and
  DEP decode (`shape-pd-ratio-instances`), PP prefill (`shape-4plus4-pp4-dpa4`), cross- vs same-node
  (`shape-same-vs-cross-node`), decode layout (`decode-dpa-vs-dcp`), async CPU KV tier (`async-cpu-tier`), decode prefix
  reuse (`context-resend-decode-radix`), aggregated serving (`shape-pd-vs-aggregated`).
- Cheap analysis before a GPU run on a new model: read `custom_all_reduce.py` (size-gated paths), SGLang
  `parse_ib_device_config()`, the router `Policy::pick_at_rank`, the draft class's `fused_shared_experts_architecture`
  (LSP/serena); search upstream for the GLM-5.2 analogues (PR #36714 fused top-k table, #31477, #29787 IndexShare, issues
  #39517 / #37648 (spec-decode GPU memory faults on ROCm; same fault class, different signature), PR #37152); read the startup log (fusion-disabled lines, "RDMA device:" per worker),
  `/server_info` `spec_accept_length`, KV usage and prefix-hit in `/metrics`. A per-GPU transfer preflight that passes
  and a coherent real-acceptance probe make the bisect unnecessary; a garble that tracks one flag makes it decisive.

## Mechanism (evidenced)

- Rail failures: Mooncake auto-discovery picks an HCA from the NUMA-local pool independently at each end; with
  physically isolated rails an off-diagonal pair is unreachable (`IBV_WC_RETRY_EXC_ERR`). Shown by experiment
  (auto: GPUs 4-7 fail both directions; pinned: 16/16 verified per rail) and by the cheap contradiction that the
  CPU-DRAM RDMA path passed over the same NICs.
- Cross-rank failures: with independent prefill/decode DP-rank picks, Mooncake used the prefill rank's same-named rail
  while the target KV lived on another decode GPU (`tx_rdma_ack_timeout`, retry exceeded); 48 failures in 600 s, all
  cross-rank, in an earlier P8D8 2P1D campaign (second-hand, from the repo issue register); one failure blacklisted
  the whole Mooncake session.
- NextN draft lost shared-experts fusion because the GLM draft class inherited the DeepSeek NextN class's
  `fused_shared_experts_architecture` value, so the gate's string compare failed and returned a reason string (code
  read + live log check). Real defect, not the garble cause (R06 coherent without the fix).
- IndexShare: the indexer top-k is seeded at draft extend and reused across draft steps; disabling it adds
  `speculative_num_steps - 1 = 4` indexer selections per verify cycle; target verify recomputes its own selection, so
  served output is unchanged; per upstream PR #29787 it moves accept length by at most +0.061 (code read).
- Fused top-k: one kernel selects top-2048 and emits physical slot indices, so the decode graph drops the wide
  page_size=1 page table; unfused adds a separate Triton transform pass (code read + upstream PR table).
- Custom-AR garble mechanism in this phase: **not established**.
- Sweep collapse: measured signatures only (KV usage 1.0, cache hit collapse, TTFT explosion, ITL falling); the
  causal chain is the packs' interpretation.

## Sub-items

### Same-rail transfer on a rail-isolated fabric (09-18) — fixed, experiment
Preflight per-GPU VRAM transfers failed on GPUs 4-7 both directions while 0-3 passed at 45.1-45.9 GB/s; it looked like
dead hardware. Pinning both ends to one NIC gave 16/16 verified per rail on each of the four NICs; C32 and C40 then had
0 cross-rail Mooncake failures. SGLang's `parse_ib_device_config()` accepts a shared list, a per-GPU JSON map, or a JSON
file path; the map needed no code change. Measured rail bandwidth 41.1 GB/s NUMA-local, ~31 GB/s cross-NUMA. The
vendor topology helper in the Infera repo (`apply_mooncake_topology_default()`) could not help: it is called only from
the vLLM path and resolves NICs via IPv4-mapped GIDs (code read). See `rail-pinning`.

### `MC_GID_INDEX=1` on IPv6-only rails — info, code read + preflight
GID index 0 is `fe80::` link-local and cannot route; preflight's `rdma-default` variant warns "auto-selected GID is
link-local, not routable". On a new fabric check GID type (IPv4-mapped vs IPv6 vs link-local) and set the index.

### Router PD DP-rank affinity (09-18) — fixed, experiment
Infera commit 99fa0406 (`Policy::pick_at_rank`) constrains decode to the prefill's effective DP rank and returns 503
instead of crossing; ported as a rust patch plus bench wiring (translating 1/0 to true/false; without the wiring the
router container got no env and the rust change was dead code). 0 affinity 503s and 0 cross-rank failures in C32 and
C40. Router knob and NIC pinning are both required; neither alone suffices. Later asymmetric layouts (PP prefill with
one DP rank, DCP decode) need it OFF (`router-dp-rank-affinity`). Companion knobs from the same fix family:
`SGLANG_ENABLE_FAILED_SESSION_PROBE=1`, `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S=30` (Infera 850d555 probes failed
sessions), `MC_ENABLE_DEST_DEVICE_AFFINITY=1`.

### Starting point C40 = 20,711 and the validated C32 = 12,448 (09-18) — reference / info
C40 = `config.full.sh` minus 2 unported items: the nightly's argparse rejected `flydsl` DSA backends and the `aiter`
top-k backend, so tilelang and sgl-kernel were substituted (verified against the image's argparse choices). C40 output
throughput 149.1 tok/s/chip, 4,128 profiled, 3 dropped `InvalidInferenceResultError` (C32: 0 errors, 1,150 profiled;
5 "Decode transfer failed" lines, all rank 3, in the final 10 s, inferred teardown aborts). C32 server prefix-cache hit
92.9-95.7 % vs 96.1 % theoretical, KV usage 59-60 %. Lesson: keep the known-working regression config separate from the
aspirational full-feature config.

### Real-acceptance AgentX T1 (09-18) — info, experiment
12,157 tok/s/chip (output 55.2/chip), TTFT p50 8.73 s / p90 56.20 s, E2E p50 16.45 s, ITL mean 16.4 ms (p95 23.3),
interactivity p50 61.3, prefix cache 96.2 % theoretical / 90.0 % server, 0/1,067 errors, 0 Mooncake failures, 0
affinity 503s. Real `spec_accept_length` per rank 2.15 / 2.3305 / 3.075 / 2.7917 (accept rates 0.23 / 0.2661 / 0.415 /
0.3583). 183/1,067 requests short; worst -96.2 %; the short ones are the long ones (median actual OSL 744 vs 239);
client cancellation, context overflow and a hard output cap excluded; cause undetermined.

### NextN draft shared-experts fusion fix — neutral, experiment
Fork commit `4350d37c5b` sets `fused_shared_experts_architecture = "GlmMoeDsaForCausalLMNextN"`; live log: "Shared
experts fusion optimization enabled" 2x, disabled line 0x, draft weights 6.90 -> 6.92 GB. Acceptance R05 (fix in) min
2.8625 vs R06 (fix out) 2.55, one sample each with overlapping ranges; the fork commit message reports ITL ratio p50
0.997 at conc 4 and accept 3.62 vs 3.60 (noise). Lesson: grep the startup log of a new model's draft for silently
disabled fusions.

### IndexShare workaround and the DSA indexer fault (09-18..09-20) — kept as mitigation then, open in this phase
`config.sh` passed `--json-model-override-args '{"index_share_for_mtp_iteration":false}'` (GLM-5.2's config.json defaults
it to true). Removing it gave garbled smoke output in an earlier campaign (repo issue register), and C40 (removed) dropped
3 invalid results (link plausible, not established). Root-cause checklist required by the issue register: token-ID diff
off/on, DSA top-k seed vs decode page-table remap, draft seed vs KV handoff vs tokenizer, graph/eager and overlap on/off,
smoke + GSM8K + long-context + AgentX warmup. The later best stack runs IndexShare true + an idle fix (`index-share-maf`).

### `SGLANG_DSA_FUSE_TOPK=0` — rejected, official source
Stopped the fault in one P8D8 run, but upstream PR #36714's table on MI355X / GLM-5.2-MXFP4 / 1P1D TP2: p50 TPOT 23.16 ms
unfused vs 7.94 ms fused, accept 3.12 both, TTFT flat. Under fused mode only sgl-kernel and flashinfer top-k backends
are allowed. Same fusion is worth ~3 % on NVIDIA H20 (#31477). Its throughput 19,575 vs a truncated fused-on run 18,819
tok/s/chip was not a clean A/B.

### DSA backend: triton for TP4 (09-19) — open in this phase, official source
The engine hard-coded tilelang. AMD's GLM-5.2 cookbook documents the MI355X MXFP4 tp=4 recipe on triton DSA backends
(five-step MTP validated) and tp=8 on tilelang; an upstream #39517 reporter found triton +54 % where aiter faulted
(NEXTN on a non-DSA model, `--attention-backend`; analogy only, not a DSA-backend result).
Tested only bundled (same-node 21,032 run). See `dsa-backend-choice`.

### JIT grouped-topk router and TOPK_V2 — open / neutral
`SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` (upstream 6657f7d8, in the v0.5.19 nightly) is on in config.full, off in
config.sh; never isolated by A/B here (second-hand: the fault analysis eliminated it as a fault cause).
`SGLANG_OPT_USE_TOPK_V2=false` was already the committed default (code read).

### Prefill HiCache observations (C40) and PR #37152 — open
`--enable-hierarchical-cache --hicache-ratio 1.5 --hicache-write-policy write_through --hicache-io-backend kernel
--hicache-mem-layout page_first` on prefill only (the launcher rejects decode HiCache together with MTP). Host pool
reached `cpu_kv_usage=100.0%` and stayed there while HBM `kv_usage` oscillated 44-59 %; prefill HBM at idle 86 % with
HiCache vs 90-91 % without, back to 90-91 % under load. Whether the saturated host pool thrashes was not determined.
PR #37152 (ROCm HiCache JIT copy kernels widened to 16/32/64/128 B groups so the 576 B fp8 MLA KV row can use JIT; K-only
host pool on HIP) was never A/B-measured: inert in T1, absent in T2, present but unpaired in P8D8.

### Role-scoped `HSA_NO_SCRATCH_RECLAIM` — info, code read
`HSA_NO_SCRATCH_RECLAIM=0` on prefill, `1` on decode (config.full, forwarded per role). No A/B.

### P8D8 vs P4D4 per chip — info, inference
Matched per-GPU load (C80 on 16 GPUs = C40 on 8 GPUs = 5 lanes per GPU): 19,513 vs 19,799 (t2f) / 20,711 (C40). A
separate P8D8 C72 with real acceptance 2.57 gave 19,327 tok/s/chip at ITL 24.01 ms. The planned screening was cancelled
by the user, who chose P8D8 directly. Normalize concurrency per GPU when comparing shapes (`shape-tp-width`).

### Same-node P4D4 shape (09-22) — kept as a fallback shape, experiment
Two containers on one 8-GPU node, KV via Mooncake. Three harness fixes invisible cross-node: (1) topology loader
rejected one node/IP appearing twice (relaxed to reject only an exact duplicate `(role, node, ip)` row); (2) SGLang
reserves a block of derived ports from `--port`, so legs at 29001/29002 overlapped 9 of 10 ports -> `ENGINE_PORT_STRIDE=256`;
(3) concurrent RCCL communicator init of two co-located legs kills one leg (`hipIpcGetMemHandle failed : invalid
argument`) -> `SAME_NODE_START_GATE=health`. Same-host KV rides HIP GPU-IPC over XGMI (Mooncake advertises the segment
as `rdma,hip` and prefers hip), proven by a client with zero RDMA transport reading an rdma-registered segment
(`same-node-hip-ipc`). One candidate node segfaulted this workload with identical kernel/driver/ROCm versions (machine
state; root cause not established) and the run moved to another node.

### Same-node rail map, per-role JIT cache, start gate — neutral / kept / open
Both legs use NICs 0-3 with rank i -> NIC i (the NUMA-local split was withdrawn: cross-device RDMA moves nothing; the map
is inert since KV goes over hip). Each role gets its own `AITER_JIT_CACHE_ROOT` (the only writable shared host path
bind-mounted into both containers; precautionary, no collision demonstrated). The `/health` gate fired in two later
bring-ups and decode still died; manual retries ~9 and ~17 min after prefill healthy came up clean (2/2); the
fixed-short-retry experiment that would tell a threshold from a race was not run.

### Same-node runs (09-22, 09-23) — milestone / kept (bundled)
Fast HiCache-off point: 843 requests, 0 aiperf errors (2 dropped), 82,291 tok/s total, TTFT p50/p90/p95 15.03 / 64.73 /
128.04 s, ITL p50 10.97 ms, KV pool 18,034,688 tokens at 98 % peak usage. Full triton + IndexShare point: 4,157 requests,
0 errors (4 dropped), 168,260 tok/s total, E2E p50 11.12 s; server GPU cache hit within 0.3 points of t2f (94.22 % vs
93.91 %), so the +6.2 % is not a cache-hit artefact. Accept gauges (3.59 / 3.5625) are forced values.

### Synthetic 8-expert model for KV-capacity study (09-23) — info, experiment
Kept routed experts 0-7 per MoE layer (2 per EP4 rank) plus the shared expert, attention/KV geometry unchanged, always
routing to all eight (`n_routed_experts=8`, `num_experts_per_tok=8`, `n_group=1`, `topk_group=1`, EP4,
`--disable-shared-experts-fusion`), MTP / HiCache / simulated acceptance off, triton DSA. Per rank P/D: post-weight
31.43 / 31.44 GB, KV pool 205.23 / 210.74 GB, KV tokens 3,990,400 / 4,097,408; fixed-length C32 4096/1024: 256/256 ok,
7,120 tok/s input+output, TTFT mean 1.126 s, TPOT 20.87 ms. Historical 256-expert logs: 119.24 GB target weight/rank and
~2.28M prefill KV tokens under a different EP/MTP/fusion config (not a controlled A/B; allocated KV not proven
sustainable at full occupancy). See `capacity-probe-truncation`.

## Sources

- pack-up 1p1d-samerail-c32-c40 (2026-09-18): README (headline, finding), notes 1-9, REPRODUCE 6-8, environment, scripts
  config / config.full, results.csv.
- pack-up mtp-garbled-decode-rootcause (2026-09-18): README (result, scope correction), results matrix.csv,
  flags-by-round, notes 1/7, patches README.
- pack-up agentx-c40-realacc (2026-09-18): README, results accept verdict, notes 2/7, patches README.
- pack-up agentx-t2sweep-simacc (2026-09-20): README (result, limitations), t2-summary.csv, t2f launch command lines,
  notes 3/4/10, spec DSA top-k indexer bug analysis 6.2/6.3/8.
- pack-up p8d8 agentx-sweep (2026-09-20): README, results.csv, sweep_results, environment, config_design.
- pack-up samenode-p4d4 agentx-c40 (2026-09-22): README, RESULT, config, harness_samenode analysis.
- pack-up samenode-triton-idxshare c40-full (2026-09-23): README, RESULT, notes, working_process, config.
- pack-up expert8-pd (2026-09-24): README, spec README.
- DSA top-k indexer bug analysis (2026-09-19), repo bench issue register 2.3 / 2.4 / 3.1, bench README.
