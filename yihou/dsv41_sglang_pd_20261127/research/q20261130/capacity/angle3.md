# Capacity angle 3: model/deployment-level memory levers in the KB (weights, activations, allocator, KFD/NIC/pinned, Mooncake, GTT)

Date 2026-11-30. Scope: PD-disaggregated serving, AgentX, throughput. Tags: [FH] = read in a KB/handbook file or our file (path given);
[2H] = second-hand inside the KB, or my arithmetic/inference. No GPU run was made for this note.

Sources (abbreviations):
- `HB/<node>` = handbook handoff `~/.claude/skills/pd-agentx-tuning/handoffs/<node>/README.md` (mirror of KB `pdx-<node>` / `kbk-<node>`
  in `/home/yihou/.cache/infera-agent-sys/knowledge/yihou/draft/handoffs/<id>/content/README.md`).
- `LC` = `~/.claude/skills/pd-agentx-tuning/references/levers-catalog.md` (section number given).
- Our stack: `mission.md`, `research/q20261130/q8_kv_cache.md` (q8), `research/q20261130/kvcmp/sglang.md` (SG), `scripts/s3_pd_lib3.sh`
  (lib3), `scripts/go_p2d2r.sh` (go), `scripts/s3_pd_p2d2r.sh` (p2d2r), packup `dsv41_sglang_pd_20261127.packup_20261129/README.md` (PK).

KB coverage note [FH]: the KB (111 draft handoffs, astk remote search) has GLM-5.2 PD material (pdx-*), GLM-5.2 decode-bench sweeps (kbk-*)
and Muse colocated material (case-muse-agentx-colocated, muse-*). It has **no Kimi-K3 or DeepSeek PD handoff**; Kimi appears only as a
recipe/env row in `HB/tool-perop-microbench/items/env/environment.md:9`. Searches "Kimi K3", "kimi", "DeepSeek", "DeepSeek V4 PD capacity"
returned only GLM/Muse nodes.

## 0. Our stack facts this note checks against [FH unless marked]

| item | value | evidence |
|---|---|---|
| shape | P2D2: P TP2 DP2 EP2 DPA, D TP2 DP2 EP2 DPA, per 4 GPUs | p2d2r:18-19 |
| mem fraction | P 0.85, D 0.85 | go:297-298 |
| weights per GPU at TP2 (r23) | 151.71 GB target + 3.52 GB draft; KV budget 81.76 GiB; free at serve start P 37.77 GB, D 19.50 GB | SG §2 table (r23 columns) |
| same at TP4 (r22) | 83.91 + 2.18 GB; KV budget 150.23 GiB; free at serve start P 36.27, D 24.09 GB | SG §2, q8 §2 |
| P chunk | `--chunked-prefill-size ${CHUNK_P:-32768}` (16,384 per DP rank) | go:280 |
| D max-running / graph | `PD_MR_D=$CONC`, `PD_GBS_D=(CONC+1)/2` -> at c640: MR 640 global = 320/rank, `--cuda-graph-max-bs-decode 320` | p2d2r:17, 27-28 |
| P max-running | 512 (256/rank at DP2) | go:296 (`PD_MR_P=512`) |
| allocator env | no `PYTORCH_HIP_ALLOC_CONF`, no `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM`; `HSA_NO_SCRATCH_RECLAIM=0` on both roles | lib3:99-107 |
| KV registration | Mooncake RDMA + GEM allocator (`PD_GEM=1`: `LD_PRELOAD libhip_gem_alloc.so`, `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`) "so KFD charges Mooncake-registered KV once, not twice"; `MC_MAX_MR_SIZE=1073741824`, `MC_DISABLE_HIP=1` | lib3:19-21, 117-125; go:295 |
| host tier | P HiCache ratio 1.5, write_through, default register path (238.58 GB/GPU at TP4; 131.45 GB/rank at TP2); D none | q8 §4; go:280 |
| weight offload, empty_cache patch, GTT pool, register-chunk env | none found in scripts/overlays (grep over the workspace) | grep, this session |
| D KV binding (P4D4 r20/r22) | not KV-bound: prealloc queue 0, full usage max 0.47, running 38-60/rank | q8 §3.1 |

The P2D2 (r23) D/P KV metrics under load are not yet available (q8 open question 11), so whether either P2D2 leg is KV-bound is not established.

## 1. Weight memory

### 1.1 TP width / DP-attention trade (weights per GPU vs KV per GPU)
- What: narrower TP raises per-GPU weights and cuts KV per GPU; wider TP (or TP+DPA) halves weights per rank.
- KB evidence: deployment-shape recommends narrow TP4 DPA instances for per-chip score; TP8 P8D8 C80 19,513 vs P4D4 C40 19,799 (uncontrolled),
  agg TP8/DP8 23,366 = 74.8 % of agg TP4 31,221 [FH HB/deployment-shape:63]. Pure TP4 (no DPA) replicates the MLA latent: 2.49M vs DP4 8.23M
  tokens [2H HB/deployment-shape:269]. "Structural alternatives when TP4 runs out of memory: TP8 / DPA (halves per-rank weights and local batch)"
  [FH HB/sweep-tp4-highconc-ep:239-240].
- Ours: P2D2 TP2 = 151.71 GB weights/GPU, KV budget 81.76 GiB vs TP4 83.91 GB / 150.23 GiB [FH SG §2]. TP2 was a user decision (mission
  2026-11-30 04:20Z: P2D2 like vLLM 1P1D). Status: **partly** (we moved away from the TP4 capacity point on purpose; the KB lever "wider TP
  for capacity" is not used in P2D2).
- Caveat: this conflicts with the user's P2D2 rule; any change needs a user decision.

### 1.2 EP for weights
- KB: EP does not move the KV pool on GLM-5.2 TP8: EP8 3,448,128 vs EP1 3,471,936 tokens/rank, target bytes 164.48 vs 165.61 GB
  [FH HB/sweep-tp8-ep8-vs-ep1:104-110]. EP off was faster in 6/6 same-node pairs at TP4 (decode bench) [FH HB/sweep-tp4-highconc-ep:"What is claimable"].
- Ours: EP2 = TP2 (expert sharding inside the TP group) [FH p2d2r:18]. Status: **used**; KB gives no capacity gain to expect from changing EP alone.

### 1.3 OffloaderV2 (routed-expert weights streamed from pinned host, prefill leg)
- Flags: `--offload-group-size G --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` (prefill only) [FH LC §3.4].
- Used on: GLM-5.2 MXFP4, SGLang v0.5.21, MI355X, prefill TP4/DPA4.
- Effect: ~1.0-1.15 GB per offloaded layer per rank, all to KV: G8 +6.9 %, G4 +15.6 %, G3 +21.7 %, G2 +32.9 % KV. Throughput same-node C48
  vs pf90 23,127: G8 22,825 (-1.3 %), G4 23,771 (+2.8 %, other node), G3 23,200 (+0.3 %), G2 21,157 (-3.2 %); cross-node G3 vs G4 +2 to +4.6 %.
  "No gain vs no-offload was isolated beyond noise" [FH LC §3.4; HB/offloaderv2 Purpose].
- Traps [FH HB/offloaderv2 Watch out]: aiter preshuffled MoE needs `is_shuffled` carried onto onloaded tensors (sglang PR #45484); only
  `cpu` mode at TP>1; two-batch overlap bypasses the hook; transient (step+1) x ~1.13 GiB per forward outside mem-fraction; competes on
  PCIe with HiCache load-back (17.8-19.0 GB/s per direction measured); copy paid on every forward (38 % partial chunks); pinned host per
  rank adds to the HiCache budget. Slow link can be a large loss (#25786: 2707 -> 422 tok/s) [2H].
- Ours: **not used** (no offload flag in lib3/go/p2d2r).

### 1.4 Draft weights smaller (FP8 / MXFP4 draft)
- KB: draft MoE online MXFP4 47,282 vs FP8 47,447 (-0.3 %), draft 6.92 -> 5.07 GB; FP8 draft was part of the step that made decode 0.95
  fit (+1.1 %); InferenceX disallows an MXFP4 draft [FH LC §6 row "Draft MoE online MXFP4", §8 row 1].
- Ours: DSpark draft 2.18 GB (TP4) / 3.52 GB (TP2) per GPU [FH SG §2]; draft dtype not checked. Status: **unclear**. Upside bounded by
  3.52 GB/GPU [2H].

### 1.5 MTP off (capacity)
- KB: +7.3 % decode KV at 0.85 (draft weights + draft graphs, not cell size); throughput trade not measured [FH LC §8; HB/decode-kv-capacity closed-doors].
- Ours: DSpark on (`--speculative-algorithm DSPARK`, lib3:135-136). Status: **not used** (would lose speculation; low priority).

### 1.6 Non-expert layers FP8 (ATOM ptpc_fp8)
- KB: ~+11 % KV on a 4-GPU decode (inference, teammate); not adopted: precision change, benchmark rule unclear [FH HB/decode-kv-capacity closed-doors row].
- Ours: **not used**. Needs correctness check per user rule 2026-11-29 10:10Z.

### 1.7 Method: synthetic expert-truncation capacity probe (which leg's capacity binds)
- What: load a non-faithful checkpoint with most routed experts removed on ONE leg; add a control arm with KV capped back via
  `--max-total-tokens` [FH HB/capacity-probe-truncation Purpose].
- GLM-5.2 same-node P4D4 C48: P-only 8 experts 25,905 (+16.1 % vs 22,306), P-only 128 experts 25,297 (+13.4 %), D-only 8 experts 23,591
  (+5.8 %), capped control 22,489 (+0.8 %) -> prefill KV capacity bound [FH ibid; LC §3.3].
- Ours: **not used**. It is the KB's tool to prove a capacity bottleneck before buying memory; outputs are garbage by design.

## 2. Static fraction and runtime headroom

### 2.1 Prefill `--mem-fraction-static` up
- KB: P 0.85 -> 0.88 +7.4 % KV; 0.88 -> 0.90 +3.7 % (22,306 -> 23,127, nodes differ); 0.92 A1 23,003 vs pf90 A1 21,859 (+5.2 %, other node)
  [FH LC §3.3]. PP4 prefill ran 0.88 with 52-67 GB free after KV [FH HB/prefill-pp4-tp1:76]. Pool is linear: ~1 % of pre-load free (~2.8 GiB)
  per 0.01 [FH HB/memory Takeaway].
- Ours: P 0.85 [FH go:297]; P free at serve start 37.77 GB at TP2 (no prefill graphs) [FH SG §2]. Status: **not used** (still 0.85).
  Arithmetic: 0.85 -> 0.90 adds ~5 x 2.8 = ~14 GiB P KV per GPU at TP2 (~+17 % of 81.76 GiB) [2H]; the runtime prefill peak at chunk 16k/rank
  was not measured, so the safe value is not established.

### 2.2 Decode `--mem-fraction-static` up
- KB: 0.93 -> 0.95 +1.1 % (47,447 -> 47,957, KV +4.2 %), 0.96 +1.2 % at C104 (unreplicated), 0.96 at C96 +0.04 %; teammate 0.85 -> 0.92
  flat at C176, +4.1 % only with higher concurrency [FH LC §8; HB/memory Result]. Kept only if KV binds (prealloc-wait high, usage >= 0.95).
- Ours: D 0.85, D free at serve start 19.50 GB at TP2 [FH SG §2]. Status: **not used**. Caveat: on P4D4 D was not KV-bound (q8 §3.1); P2D2
  D binding not yet measured.

### 2.3 All-rank conditional `torch.cuda.empty_cache()` (decode patch)
- What: every 8 decode iterations on every rank, if `mem_get_info` free < 6 GiB call `empty_cache()` (patch `items/code/03-ec2-allrank.decode.patch`).
- Effect: DCP4 decode 0.85 -> 0.88 with patch 25,941 -> 27,685 (+6.7 %, other node, single run); 0.92 + patch stable but -18.6 %; TP0-only
  placement fails [FH HB/allocator-empty-cache Purpose/Watch out; LC §8]. Diagnosis: reserved minus allocated grew 15-17 GiB.
- Ours: **not used**. Only relevant if a higher D fraction aborts with flat live tensors.

### 2.4 Allocator env (`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `garbage_collection_threshold`)
- GLM decode: expandable_segments gap 16.6 GiB, GC 0.9 gap 15.4 GiB, both still aborted -> rejected [FH HB/allocator-empty-cache:45, 88, 148].
  GLM decode-bench C160: +/- expandable_segments still capture OOM on a 962 MiB block [FH HB/sweep-tp4-highconc-ep:143-168]. Teammate prefill
  GC 0.8 + fraction hook + role-scoped scratch env: HBM peak 99 % -> 93 % [2H HB/memory:158].
- Muse colocated recipe carries `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (no isolated A/B) [FH HB/case-muse-agentx-colocated/items/command:41].
- Ours: **not used**. KB prior: no effect on GLM aborts.

### 2.5 Scratch env (out-of-allocator HSA scratch)
- `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`: Muse TP4 colocated, 4/6 runs aborted `HSA_STATUS_ERROR_OUT_OF_RESOURCES` at ~0.2 GB free; with the
  env 47,995.1 vs control 48,011.1 (~0 %) and every later run clean; kept as stability default, mechanism "consistent, not proven"
  [FH HB/muse-tp4-scratch-crash:1-30].
- Role-scoped `HSA_NO_SCRATCH_RECLAIM` (prefill 0, decode 1; Infera commit a325c0f), code read only, no A/B [FH HB/memory:290-293; LC §8].
- Ours: `HSA_NO_SCRATCH_RECLAIM=0` on both roles, no `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM` [FH lib3:102]. Status: **partly** (decode=1 not set;
  async-reclaim env not set). Value: stability enabler for higher fractions, no throughput claim.

### 2.6 `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`
- Present in the Muse 1106 TP4 recipe (mem 0.86) and the Kimi-K3 cookbook env row [FH HB/case-muse-agentx-colocated/items/env/environment.md:12;
  HB/tool-perop-microbench/items/env/environment.md:9]. Semantics not documented in the KB; whether it exists in our image was not checked.
- Ours: **not used / unclear**.

### 2.7 Guard: free memory after capture + host sysfs VRAM sampler
- KB: aborts at 2.22-7.66 GB free after capture (DPA4) and survivals at 2.65-13.27 GB; "a necessary guard, not a threshold"; engine-printed
  "after capture" free is not the runtime minimum (Muse TP1 26 GB -> <0.2 GB) [FH LC §8; HB/muse-tp4-scratch-crash Watch out 4].
- Ours: free-at-serve-start read from logs [FH SG §2]; no per-GPU VRAM sampler in go (gauges only, go:283-289). Status: **partly**.

## 3. Activation / workspace memory

### 3.1 Prefill chunk size
- KB: `--chunked-prefill-size` is global / DP size [FH LC §3.2]. DPA chunk 32768 -> 65536 (8192 -> 16384/rank): A1 ~-1 %, A2 crashed HSA OOR;
  DPA 4K -> 8K per rank -4.47 % (S); PP4 8192 -> 4096 void at decode mem 0.93 [FH LC §3.2].
- Ours: 32768 global = 16,384/rank at DP2 [FH go:280]. Status: **used** (as chosen); smaller chunk as a headroom lever **not tested**.

### 3.2 CUDA-graph capture set (`--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode`)
- KB: graph bs does not change KV (pool sized before capture), only post-capture headroom; coarse 11-size list -8.9 % and freed ~0.9 GB
  (rejected); DCP graph max 128 -> 96 +4.35 GB free, +1.8 % (neutral); per-rank cap 64 -> 80 void (OOR) or neutral; set max-running = graph
  max [FH LC §5.3; HB/decode-max-running-graph-bs Takeaway 1-5].
- MTP depth K5 -> K3: verify graph 10.51 -> 7.46 GB/rank; enabled decode 0.95 [FH HB/mtp-depth:194-198].
- Ours: D max-running 320/rank = graph max 320/rank at c640; ~19 GB of decode graphs at TP4 (q8 §2). Status: **used** (max-running = graph
  max); trimming graph memory to fund a higher D fraction **not used**.

### 3.3 Context length (graph page tables)
- KB: DCP4 graph page tables sized by 1M context; 262144 freed to 15.06 GiB vs projected ~8.3 GiB, but 11.7 % of AgentX inputs exceed 256K ->
  unusable [FH HB/memory:112].
- Ours: **not used**; KB marks it unusable for AgentX.

### 3.4 Collectives buffers (custom all-reduce)
- KB: DCP4 custom AR = 14.03 GiB allocated before weights (KV -8.9 %); DPA4 at 0.95 custom AR off +148,096 tokens/rank, free 5.80 -> 6.27 GB,
  decode step p50 +7 % [FH HB/memory step 7 table; Result llr45].
- Ours: not checked whether custom AR is on in D (only `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` set, lib3:101). Status: **unclear**.

## 4. KFD / NIC / pinned memory / Mooncake / GTT

### 4.1 KFD double count of NIC-registered VRAM
- KB: GLM-5.2 registered each per-layer torch allocation; "post-capture VMM KV sizing off, custom mem pool unset" [FH KB pdx-kv-transfer
  content/README.md:234]; `MC_USE_HIP_IPC=0` (fabric/VMM) segfaulted `register_memory` 4 MiB-117 GiB and stranded ~263 GiB VRAM -> never set
  [FH KB pdx-same-node-hip-ipc :55; pdx-kv-transfer :228]. Same-node: force HIP IPC with `MC_TE_FILTERS=<non-existent device>` (not NIC-pinned)
  [FH LC §4]. The KB has no handoff on the KFD double count itself (grep "double count|GEM" found none).
- Ours: GEM allocator (our own fix, debug/gem_alloc_plan.md) [FH lib3:19-21, 124-125]; PK r1b: GEM at mem 0.85 "enables 0.85" [FH PK row r1b].
  Status: **used** (our fix; not from the KB).

### 4.2 `MC_MAX_MR_SIZE=1073741824` (ionic 2 GiB MR limit)
- KB: ionic max_mr_size 2 GiB; 1 GiB-aligned split buffers failed `Invalid argument [22]` [FH KB pdx-kv-transfer :224]. Ours: **used** (lib3:117).

### 4.3 GTT host pool (sglang PR #42553) + `HSA_USERPTR_FOR_PAGED_MEM=0`
- KB: host pools from one exact-size `hipHostMalloc` GTT allocation instead of `hipHostRegister`; GTT = MemTotal/2 node-wide (1,477 GB per GPU
  read); fits <= ~280 GB/rank; used at 260 GB/rank on the 10-20/10-21 stacks; throughput benefit unverified (+5.1 % at C8 second-hand)
  [FH LC §3.5; HB/hicache:65, 128; HB/case-crossnode-g3x1:298-304].
- Ours: base uses the default register path [FH q8 §4]; r21 prepared an "h3g" arm with `HSA_USERPTR_FOR_PAGED_MEM=0` for ratio 3, stopped
  ("premise refuted") [FH scripts/go_r21host.sh:3,30; PK r21]. Status: **not used** in the base.

### 4.4 `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`
- KB: host pools > 256 GiB/rank are chunk-registered; JIT kernels translate only the base pointer -> prefill memory access fault; 512 fixes
  it, pool to ~100 % with 0 faults [FH LC §3.5, §10; HB/hicache:64, 203].
- Ours: 238.58 GB/GPU at ratio 1.5 (< 256 GiB) [FH q8 §4]; PK r10/11 "TP2-P with HiCache 1.5 x2 ... not run (2x1.5 fails host register)"
  [FH PK]. Status: **not used**; needed only if a host pool per rank exceeds 256 GiB.

### 4.5 Host pinned budget guard
- KB: per-rank pinned = HiCache size x (1 + aux pools; DSA indexer host pool +0.229 x KV on GLM) x ranks vs free RAM, GTT cap and the
  InferenceX DRAM rule (1,499 GB per 4-GPU server; 500 GB/rank = 2.46 TB = 1.64x, flagged "pub") [FH HB/hicache:22-23, 78-85, 183;
  HB/case-crossnode-g3x1/items/command:142-151 `gtt_guard`]. Teardown of 450 GB/rank pools drained VRAM ~25-30 min [FH HB/hicache:207].
- Ours: P HiCache 954.3 GB per 4-GPU engine at TP4 [2H q8 §4] (< 1,499 GB). Status: **partly** (no scripted guard).

## 5. Deployment shape as a capacity lever

### 5.1 P:D ratio / instance count
- KB: narrower decode P8D4 19,259 vs P8D8 22,521 (-14.5 %, decode KV-bound: 1,597 requests blocked on D KV) [FH HB/deployment-shape:265; LC §2].
  Recipe: re-sweep concurrency after any capacity change [FH LC §1].
- Ours: P2D2 equal halves (1P1D per 4 GPUs) [FH p2d2r]. Status: **used as user-mandated**; alternative ratios not explored in P2D2.

### 5.2 Prefill PP4 x TP1 (each stage holds only its layers' weights; one KV pool)
- KB: GLM best stack used PP4 prefill: one logical pool 10.74 M tokens, mem 0.88 with 52-67 GB free; garble hazards with
  `SGLANG_PP_COMM_OVERLAP=1` / `--pp-async-batch-depth 1` [FH HB/prefill-pp4-tp1:6, 25-26, 76, 194-195].
- Ours: **not used** (P is TP2 DP2 DPA).

### 5.3 DCP decode (shard KV across ranks)
- KB: DPA4 26,321 vs DCP4 25,197 (DPA +4.5 %); index-K replicated (~17 GiB/GPU sharding not built) [FH LC §6 DCP rows].
- Ours: **not used**; KB verdict negative for MLA/DSA on this hardware.

### 5.4 Decode extra slots trap
- `--disaggregation-decode-extra-slots` default = 2 x per-worker running when per-worker <= 32, else 0 (`pd_disaggregation_hook.py:142`); raising
  max-running past 128 at DP4 silently removes transfer-queue slot headroom (code read, untested) [FH HB/decode-kv-capacity closed-doors].
- Ours: D per-worker 320 (> 32) -> extra slots 0 by that rule, if the same code is in our image [2H; not checked in the image].

## 6. Cross-angle items seen while reading (owned by other angles, listed for completeness)
- Muse FOOWW `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`: +5.4 / +5.8 / +6.3 % same-node, Muse TP4 colocated (hybrid SWA, unified
  radix cache) [FH HB/muse-fooww-prefix-reuse:1-25]. Whether the DSv4 HIP radix / swa-prefix-tails path consults this env: not checked -> **unclear**.
- HiCache E1 `SGLANG_EVICT_HEADROOM_TOKENS=524288` (+2.8 % mean, patch, write_back) and `write_back` policy (+19.3 % teammate prefill-bound)
  [FH LC §3.5]; ours write_through, no E1 -> **not used**.

## 7. Not-yet-used remedies (this angle)

| # | remedy | KB effect | source |
|---|---|---|---|
| 1 | Synthetic expert-truncation probe per leg + capped control (proves which leg's capacity binds) | P-only +16.1 %, D-only +5.8 %, control +0.8 % (GLM) | HB/capacity-probe-truncation |
| 2 | P `--mem-fraction-static` 0.85 -> 0.88/0.90/0.92 (P has 37.77 GB free at serve start on TP2) | +3.7 % / +5.2 % (other node) | LC §3.3 |
| 3 | D `--mem-fraction-static` up (D 19.50 GB free on TP2), only if D KV binds | +1.1 % (0.93->0.95), +1.2 % (0.96) | HB/decode-mem-fraction, LC §8 |
| 4 | OffloaderV2 expert offload on P (`--offload-group-size 3/4 --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` + PR #45484) | KV +15.6-21.7 %; tput +2.8 % / neutral | HB/offloaderv2, LC §3.4 |
| 5 | All-rank conditional `empty_cache()` decode patch (enabler for higher D fraction) | +6.7 % with 0.88 (DCP4, single) | HB/allocator-empty-cache |
| 6 | `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`; D `HSA_NO_SCRATCH_RECLAIM=1` (ours: 0 both) | stability, ~0 % cost | HB/muse-tp4-scratch-crash, HB/memory hsa-oor-headroom |
| 7 | Trim decode graph memory (MTP verify graph / capture list) to fund a higher fraction | K3 verify 10.5 -> 7.5 GB enabled 0.95 | HB/mtp-depth, HB/decode-max-running-graph-bs |
| 8 | Custom AR off on D if it is on (unclear in ours) | +148,096 tokens/rank, step +7 % | HB/memory (llr45) |
| 9 | GTT host pool PR #42553 + `HSA_USERPTR_FOR_PAGED_MEM=0` | fits <= ~280 GB/rank; tput unverified | HB/hicache, HB/case-crossnode-g3x1 |
| 10 | `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` when a host pool > 256 GiB/rank | fixes MAF (enabler) | LC §3.5/§10 |
| 11 | Smaller/FP8 draft weights (draft dtype unclear in ours) | +1.0 % bundle; MXFP4 -0.3 % | LC §6, §8 |
| 12 | Prefill PP4 x TP1 (per-stage weights, one pool) | GLM best-stack prefill | HB/prefill-pp4-tp1 |
| 13 | Allocator env `expandable_segments` (Muse carries it; GLM: no effect) | none isolated | HB/allocator-empty-cache |
| 14 | `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` (Muse/Kimi recipe; semantics unread) | not isolated | HB/case-muse-agentx-colocated |
