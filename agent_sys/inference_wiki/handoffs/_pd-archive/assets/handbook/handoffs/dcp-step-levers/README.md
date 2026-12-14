# DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)

## Purpose

What this is: the per-step levers measured on a **decode context parallel (DCP) decode** (decode TP4 = DCP4, one DP
group, EP4 MoE, EAGLE 5/1/6, MLA latent KV + DSA sparse-attention indexer) of GLM-5.2 on MI355X with SGLang, and the
method used to find and judge them: a per-category kernel breakdown of one verify step, a per-GPU work model
(replicated vs split work), estimate-before-build arithmetic, and a fixed-batch decode microbenchmark ("decodebench")
with swapped GPU halves at several context lengths.

Bottleneck it applies to: a **decode-bound** PD deployment whose decode runs attention tensor/context parallel
(attn_tp > 1), so each layer carries extra collectives (Q all-gather, LSE all-to-all, o_proj and MoE all-reduces) and
any work that is replicated across the attention group (a sparse-attention indexer that scores the whole context, the
latent projections) is paid W times.

Transferability: **[layout:DCP]** (GLM-5.2 numbers are MLA/DSA). The method (trace -> work model -> estimate -> decodebench across context
lengths) is model-agnostic; custom all-reduce on an attn_tp > 1 decode is [agnostic] for any TP-attention decode; the
q-rep dtype gate, the split indexer and the a2a merge are specific to MLA + DSA-style indexers under DCP in SGLang ROCm.

Takeaway for a new model: on a CP/TP-attention decode, **collectives and replicated indexer work dominate** the step
(one GLM-5.2 verify step: RCCL 17.8 ms + indexer logits 15.6 + indexer top-k 9.3 of 70.6 ms). Four levers cut the
fixed-batch step on GLM-5.2 (custom AR -6..-11 % at 34K; kv_b BF16 + split indexer together -13 % at ~180K, N = 32;
never measured as one combined A/B): (1) custom all-reduce on (-3.5..-3.9 ms/step at 34K, but ~14 GiB
per GPU of KV budget); (2) make the Q-replication path actually run (it was silently inert because of a weight-dtype
gate; -1.6..-1.7 ms/step); (3) split the replicated indexer across ranks with a fused exact top-k merge (a loss at 34K,
-4.4..-9.2 ms/step at 200K: decide at the workload's real context); (4) keep the single-collective a2a merge backend.
None of them closed the gap to a DP-attention decode on GLM-5.2 (parent handoff). Measure each one at fixed batch and
at the real context mix; short end-to-end smokes misled twice.

## Tree position

- Parent handoff: `decode-dpa-vs-dcp` — Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4).
- Ancestors: `decode` (Decode leg) -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate nodes): DCP4 verify-step kernel breakdown; per-GPU work model (DCP vs DPA);
  custom all-reduce on a TP-attention decode (+ AR/RMSNorm fusion precondition, memory cost); `KEEP_KV_B_BF16` q-proj
  replication (dtype gate, estimate vs measurement, memory accounting); split decode indexer (Variant A vs B decision
  rule, torch merge shelved, fixed per-layer cost fixes, Triton sort merge, Triton radix merge); a2a vs ag_rs merge
  backend; index_share for MTP (neutral); MoE EP4 vs EP1 on the DCP decode (one pair); the ATOM (Infera PR #209) DCP
  decode patches and the open SGLang candidates P14/P16/P19/P20/P22/P23 (code read).
- Cross-links: `related -> kernel-ab-protocol` (the A/B method used here: decode-only, one variable, decodebench with
  swapped halves).
- Siblings under the parent: `dcp-on-pd-enablement` (how DCP was enabled under PD), `dcp-memory-overheads` (index-K
  replication, custom AR 14 GiB, HSA OOR aborts), `dp2-dcp2-hybrid`.

## How to run

Knobs (SGLang branch state 2026-10-21/22: main `fda84f80b7` + PR #44322 + local DCP-PD commits, head `93034eba91`;
decode leg only; names may differ upstream later). `items/command` has the full procedure.

| Lever | Knob | GLM-5.2 value kept | Default | Gate / check |
|---|---|---|---|---|
| Custom all-reduce | drop `--disable-custom-all-reduce`; add `--enable-aiter-allreduce-fusion` | on + fusion on | AR on unless disabled | 40-concurrent sim-off correctness check; grep KV `max_total_num_tokens` (costs ~9-10 % KV) |
| Q-proj replication | `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` (local branch; upstream draft #46828) with `--dcp-replicate-q-proj` | on | env off; q-rep flag True under a2a | startup log `prepared full-head Q weights for 78 MLA layers` (inert: `for 0 MLA layers`) |
| Split decode indexer | `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1` + `SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1` | on (radix merge, `93034eba91`) | off | decodebench at 34K and at the workload's context (~180-200K here) |
| Merge backend | `--dcp-comm-backend a2a` | a2a (unset resolves to a2a on HIP) | a2a on HIP | none needed |
| MTP index share | `index_share_for_mtp_iteration` (`--json-model-override-args`) | false on PD (must match both legs) | checkpoint config sets true | neutral at 34K |
| Graph coverage | `--cuda-graph-max-bs-decode` >= expected running | 64 (later 96) | — | decode log graph share; one DP group holds the whole batch |

Procedure (a suggested order, not a checklist to complete; one variable per A/B, against the step before; skip
steps whose answer you already have):
0. **Analyse before spending GPU hours** (see "Open directions"): read the code path of the lever, search upstream
   issues/PRs, and read existing traces/logs. Run an experiment only when it can tell named hypotheses apart; some
   levers are settled by a log grep or a trace share alone.
1. **Trace one decode step** at the operating point (CUDA graph on, real load, nothing else on the node). Break kernel
   time into categories (collectives, indexer logits, indexer top-k, MoE, GEMM, attention, merge, copies). Check that
   the target-verify graph launch actually carries kernels (on GLM-5.2 only 1 of 20 verify launches did).
2. **Write the per-GPU work model** for the candidate layouts: which work is split over attn_tp/DCP, which is
   replicated (indexer, `fused_qkv_a`), which collectives DCP adds (Q all-gather, LSE a2a, top-k remap).
3. **Grep startup logs for "feature active on N layers" lines** (q-rep: `prepared full-head Q weights for N MLA
   layers`; fused indexer decline `row count is outside [1, 48]`). A default-on path can be inert.
4. **Estimate before building**: payload x microbenchmarked collective latency x layers, minus added compute; for a
   split of replicated work, break-even = exchange cost / fraction removed.
5. **Decodebench A/B**: two identical 4-GPU mixed servers (sim acceptance on, graph on, cached prompts), one per GPU
   half; waves of N = 8/16/24/32 concurrent requests with `ignore_eos`; median step ms over decode-log lines with
   running == N; then **swap halves** and repeat. Run at 34K and at the workload's real per-request context (measure
   it first: here ~180K per decode request, max ~700K).
6. **Sim-off correctness gate per arm** (exact-answer + passkey 8K/34K/96K, then 40 concurrent requests) before any
   end-to-end run.
7. **End-to-end PD A/B** at fixed concurrency (score, TPOT, decode ms/step vs running), one variable.

Decision rule: keep a lever if the decodebench delta reproduces across both GPU halves (cells agree within ~0.6 ms
here) at the workload's context and the sim-off gate passes; then confirm end to end. Reject a kernel change that wins
only at contexts the workload does not have. Price memory-costing levers (custom AR, q-rep) against KV capacity only
when the decode is KV-bound (KV usage was 0.43-0.47 at C40 in these PD runs, so not binding then). The sim-off
correctness gate is the one step not to skip; the rest is guidance and a minimum bar, and polishing numbers beyond
what discriminates the hypotheses is a waste. If several one-knob levers in a row land inside the noise band, stop
tuning levers and revisit the layout (see "Open directions").

## Result

GLM-5.2-MXFP4 on MI355X, SGLang ROCm DCP branch. Run labels: `pdBeperf-rN` = PD perf rounds (same-node 1P1D P4D4,
prefill TP4 + DPA4 without DCP, decode TP4/EP4 + DCP4, EAGLE 5/1/6, AgentX C40, sim acceptance 3.61, score = total
tok/s / 8 GPUs); `T7..T18` = decodebench tests (mixed 4-GPU servers, sim 3.61, graph, max-running 80, graph bs 64,
`HSA_ENABLE_SDMA=0` on the amdgpu 6.16 node). Step ms = 1000 x running x accept / gen tok/s per TP0 decode log line.

### Step breakdown (the evidence that picked the levers)

| Item | Value | Date | Evidence |
|---|---|---|---|
| pdBeperf-r2 decode trace, one target verify bs 24 (144 rows), custom AR off, legacy (unsplit) indexer | 70.6 ms: RCCL 17.8 (25.2 %, 314 kernels, ~4 per layer), indexer logits 15.6 (22.1 %), MoE GEMM 10.3 (14.6 %), indexer top-k 9.3 (13.1 %), other GEMM 8.0 (11.4 %), sparse MLA 3.4 (4.9 %), rest ~6 | 2026-10-21 | experiment, one sample |
| Same trace, draft + draft-extend launches | 3.41 ms each, ~6.8 ms per cycle | 2026-10-21 | experiment |
| Reference: DP-attention decode (DPA4), top kernels | NCCL 17 %, MoE fp4 gemm1 15.6 %, sparse MLA 13.6 %, indexer paged-MQA 9 %, MoE gemm2 7.7 %, top-k 4.5 % | earlier campaign (2026-10) | experiment (other layout, 8 steps, DP0 batch 8-9; not matched load) |
| Indexer vs the split break-even (derived) | ~25 ms per verify (logits 15.6 + top-k 9.3 + prep 0.4) vs 3.7 ms break-even | 2026-10-21 | inference from the trace + microbench |

The four RCCL calls per layer are the DCP Q all-gather, the DCP LSE a2a, the o_proj all-reduce and the MoE all-reduce
(code read); the kernel name does not say which is which, so the trace cannot split RCCL time by collective.

### Lever runs

| Run / item | Reference | Value | Delta | Conc. / N | Context | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|
| Custom AR ON vs OFF, decodebench (2 pairs, halves swapped) | OFF 36.9 / 47.1 / 56.75 / 62.75 ms | ON 33.05 / 43.6 / 53.0 / 59.15 ms | -3.9 / -3.5 / -3.8 / -3.6 ms (-11 / -7 / -7 / -6 %) | N 8/16/24/32 | 34K | 2026-10-21 | kept | experiment |
| Custom AR, PD end to end: pdBeperf-r2 -> r4 (also NCCL_DEBUG INFO -> off) | r2 A1 16,670 / A2 17,053 tok/s/chip | r4 A1b 17,473 / A2 18,321 | +4.8 % / +7.4 %; TPOT 21.5 -> 19.7 ms (A2) | C40 | AgentX | 2026-10-21 | kept (confounded) | experiment, one run each |
| Custom AR, KV cost (mixed, mem 0.85) | OFF 9,764,352 tokens | ON 8,894,208 | -8.9 % KV (OFF is +9.8 %) | — | — | 2026-10-21 | info | experiment |
| Custom AR, memory probe (decode only, mem 0.92) | AR ON free before weight load 270.13 GiB | AR OFF 284.16 GiB | AR buffers 14.03 GiB/GPU; KV +9.2 % with AR off | — | — | 2026-10-22 | info | experiment |
| Custom AR, mixed AgentX smokes (600 s) | OFF 20,948 tok/s/GPU | ON 17,102 | -18 % | C40 | AgentX | 2026-10-21 | void (noisy smoke; contradicted by decodebench) | experiment |
| `KEEP_KV_B_BF16` (q-rep active, 78 layers), decodebench T10 (2 pairs) | ref 33.35 / 43.8 / 53.1 / 59.3 ms | 32.9 / 42.2 / 51.35 / 57.6 ms | -0.4 / -1.6 / -1.7 / -1.7 ms (~-3 %) | N 8/16/24/32 | 34K | 2026-10-21 | kept | experiment |
| `KEEP_KV_B_BF16`, capacity (T10) | ref weights 102.23 GB, KV 8,894,208 | 102.57 GB, KV 8,869,376 | +0.34 GB/GPU weights, KV -0.28 % | — | — | 2026-10-21 | info | experiment |
| `KEEP_KV_B_BF16`, mixed AgentX (fresh stack, other sha) | 26,277 tok/s/GPU | 26,152 | -0.5 % (noise) | C40 | AgentX | 2026-10-21 | neutral | experiment, one run each |
| q-rep estimate before building | — | net -2..-5 ms/step (3-8 %), memory +6.5 GB/GPU | — | bs 16-32 | — | 2026-10-21 | info | inference (later measured: -0.4..-1.7 ms) |
| Split indexer, torch merge (Variant B), T7 (2 pairs) | ref 33.25 / 43.5 / 53.0 / 59.2 ms | 33.5 / 49.5 / 59.2 / 65.7 ms | +6 ms at N >= 16 (+11-14 %) | N 8/16/24/32 | 34K | 2026-10-21 | rejected | experiment |
| Split torch + owned pages once per forward, T9 (2 pairs) | ref 35.0 / 49.05 / 60.85 ms | 35.15 / 50.8 / 60.8 ms | parity | N 8/16/24 | 150K | 2026-10-21 | rejected | experiment |
| Split torch, AgentX smokes T5 / T6 (halves swapped) | ref 17,409 / 16,960 | split 19,542 / 16,914 | +12 % / -0.3 % | C40 | AgentX | 2026-10-21 | void (T5 outlier) | experiment |
| Split + Triton pack + sort merge, T12 (3 pairs) | ref 42.1 / 51.2 / 57.9 (34K); 47.7 / 59.1 (150K) | 44.4 / 53.8 / 60.2; 46.5 / 56.2 | 34K +2.0..+2.6 ms; 150K -1.1 / -2.9 ms; merge 102 us/layer | N 16/24/32; 16/24 | 34K / 150K | 2026-10-21 | superseded | experiment |
| Split + Triton radix-select merge (`93034eba91`), T15 (2 pairs) | ref 42.1 / 51.4 / 57.85 (34K); 47.75 / 59.0 (150K) | 43.25 / 52.4 / 58.7; 44.9 / 54.85 | 34K +0.5..+1.5 ms; 150K -2.6..-3.1 / -4.1..-4.2 ms; merge 46 us/layer | N 16/24/32; 16/24 | 34K / 150K | 2026-10-22 | kept | experiment |
| Same, T16 at the PD operating point (2 pairs) | ref 50.1 / 62.65 / 72.45 ms | 45.7 / 56.0 / 63.3 ms | -4.4 / -6.6 / -9.1..-9.2 ms (-13 % at N 32) | N 16/24/32 | ~200K | 2026-10-22 | kept | experiment |
| kv_b BF16 + split + Triton together vs all off, T18 (one pair, halves not swapped, amdgpu 6.14 node) | OFF 50.0 / 62.3 / 71.2 ms | ON 45.0 / 54.8 / 61.7 ms | -5.0 / -7.5 / -9.5 ms (-13 % at N 32) | N 16/24/32 | ~180K | 2026-10-22 | kept | experiment, one pair |
| PD: pdBeperf-r5b A1 (r4 + kv_b BF16 + split Triton + debug agent off + other node/driver/sha) | r4 A1b 17,473 tok/s/chip, 69.4 ms/step | 19,400, TPOT 17.3 ms, 52.7 ms/step @ 16.7 running | +11.0 % | C40 | AgentX | 2026-10-22 | kept (not attributable to one knob) | experiment, one run |
| `--dcp-comm-backend a2a` vs `ag_rs` | ag_rs: LSE all-gather + fp32 reduce-scatter (2 collectives/layer) | a2a: one bf16 all_to_all of output + LSE | — | — | — | 2026-10-21 | kept (not run) | code-read |
| `index_share_for_mtp_iteration` true vs false, T11 (sim off, 2 pairs) | false 33.05 / 43.35 / 53.35 / 59.5 ms | true 32.8 / 43.3 / 53.05 / 59.35 ms | <= 0.3 ms | N 8/16/24/32 | 34K | 2026-10-21 | neutral | experiment |
| MoE EP4 vs EP1 on the DCP4 decode (both with kv_b + split), T18 (one pair, not swapped) | EP4 45.1 / 54.7 / 61.6 ms | EP1 42.2 / 52.9 / 59.8 ms | -2.9 / -1.8 / -1.8 ms | N 16/24/32 | ~180K | 2026-10-22 | open (not run end to end) | experiment, one pair |

Medians per arm above are the mean of the two GPU-half cells when two pairs ran; per-cell values are in
`items/result/decodebench.md`. Accept length was 3.55-3.67 in every sim cell.

Noise band / replicates: decodebench cells reproduced across GPU halves within ~0.6 ms (custom AR, T10, T15, T16);
T18 ran one pair without swapping. End-to-end PD numbers are single runs; closed-loop AgentX scores in this campaign
varied by ~3 % between runs, and the r2 -> r4 and r4 -> r5b comparisons changed more than one variable. 300-600 s
smokes are not scores (two of them pointed the wrong way here).

### What the levers did not do
The DCP4 decode stayed slower per step than the DP-attention decode at equal load after all of these (parent
handoff `decode-dpa-vs-dcp`: e.g. 55.5 vs 41.9 ms at N = 24 in graph mode; best DCP PD 31,128 vs DPA PD 34,288
tok/s/chip with the same PP4 prefill at C72/C80). All later DCP runs (cross-node, PP4 prefill) carried custom AR on,
kv_b BF16 and the split Triton indexer; none of them was ablated end to end on that stack.

## Environment

Placeholder environment; details in `items/env/environment.md`.
- Hardware: 8 x AMD Instinct MI355X (gfx950) per node. Decodebench: one `<bench-node>` (amdgpu 6.16.13,
  `HSA_ENABLE_SDMA=0`) running two 4-GPU servers (GPUs 0-3 / 4-7, pinned to the matching NUMA CPU set); T18 on a
  6.14.14 node; PD rounds same-node 1P1D (prefill GPUs 0-3, decode GPUs 4-7, Mooncake over XGMI).
- `${IMAGE}` = upstream `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` (+ Mooncake PR #4340 build for PD);
  sglang 0.5.22.dev20261020, aiter 0.1.25.dev178, triton 3.7.0 (ROCm 7.2.0), torch 2.9.1+rocm7.2.0, ROCm 7.2.0.
- SGLang source mounted over the image's `python/sglang`: main `fda84f80b7` + PR #44322 + local commits; lever commits:
  kv_b BF16 `636cc68dd0`; split indexer `a78ff55a8b`, `a04c3f8e0c`, `6ffb90ae6b`, Triton `0347a6d47e`, radix
  `a6ea78e322` + compile fix `93034eba91`.
- Model `${MODEL_DIR}` = GLM-5.2-MXFP4: 64 heads (16 per rank at TP4), 78 target MLA layers, q_lora 2048,
  kv_lora 512, qk_nope 192, rope 64, v_head 256, index_topk 2048, 21 full indexer layers, 1 NextN draft layer;
  `q_b_proj` and `kv_b_proj` are BF16 in the checkpoint (quark exclude list).

## Watch out

- **Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) is timing only.** Every perf number here used it;
  correctness comes only from the separate sim-off gates (5-request gates in PD; 40/40 in decodebench arms). A
  40-concurrent sim-off check of the DCP4 PD decode in graph mode was still pending when the work stopped.
- **The levers ran on a stack that garbled in PD graph mode (DP2 x DCP2 decode, sibling `dp2-dcp2-hybrid`).** Sim-off,
  graph, 40-concurrent fresh-seed checks through a PD router with custom AR on + kv_b BF16 + split Triton indexer:
  3/200 garbled (first tokens right, then junk); index_share true 13/240; split indexer off 27/320; eager 0/40 (one
  round). Rates are not separable from round-to-round variance; the split indexer is not the sole cause; not bisected
  (recorded as a known risk). The same round with custom AR off could not run in graph mode (decode aborted at graph
  capture, `hipErrorCapturedEvent` from the RCCL watchdog on the attn-TP all-reduce).
- **Custom AR and correctness:** on GLM-5.2, decode custom AR was part of a garbled-output root cause on a TP4/DP4
  decode in an earlier campaign (with IndexShare off), and a teammate's later bisect linked garbling to a PP overlap
  knob plus decode custom AR (second-hand). On the DCP4 decode AR on/off both passed 40/40 in mixed mode; the DCP4 PD
  decode was gated with 5-request checks only. Gate it under concurrency on your stack.
- **Custom AR costs KV**: 14.03 GiB/GPU of buffers allocated before weight load, charged to the KV budget (-8.4..-8.9 %
  tokens). A teammate recommended AR off for a capacity-bound DCP4 decode at C80 (plan, not measured).
- **A default-on lever can be inert.** `--dcp-replicate-q-proj` resolved to True but prepared 0 target layers because
  the gfx950 loader converts GLM's BF16 `kv_b_proj` to FP8 and q-rep requires BF16/FP16 `w_kc`. Grep the log line.
- **q-rep memory is allocated after KV sizing**: full-head `q_b` + `w_kc` copies for 79 layers (code estimate
  5.86 GiB; observed window between pool end and graph capture 5.29 GiB, which also holds backend init). It eats
  post-pool headroom, not KV; the +0.34 GB/GPU weight delta in T10 does not show it. The pre-build estimate (+6.5 GB)
  and the measured weight delta disagree and are not reconciled. A teammate's plan put it at ~5 GB extra and advised
  against it when capacity-bound (second-hand, not measured).
- **q-rep and the fused rope/KV-write kernel exclude each other on this branch**: q-rep disables
  `fuse_bmm_rope_cache`, and the fused fp8 bmm + rope + KV-write path is also gated on `dcp_size == 1` and FP8 kv_b
  (code read; the unfused path cost ~+3.0 ms per step in an eager matched-load kernel diff).
- **The split indexer loses at short context**: torch merge +6 ms at 34K (about 40 extra small kernels per indexer
  layer, ~840 per verify, code read); even the Triton radix version is +0.5..+1.5 ms at 34K. It pays only at
  >= ~150K. Measure the workload's context first.
- **The gfx950 fused indexer serves only <= 48 rows** (verify rows = 6 x batch with EAGLE 6), so at low batch the
  split hook never runs on verify; its decline is logged once at capture. A split A/B at N <= 8 tests nothing.
- **Triton CPU-interpreter tests passed for a kernel that did not compile on GPU** (`constexpr` reassigned inside
  `tl.static_range`, triton 3.7 amd). Gate GPU compile before scheduling A/Bs.
- **Collective dtype gates**: the split indexer's int32 `[2, rows, topk]` exchange misses SGLang's aiter custom
  all-gather (fp32/fp16/bf16 only) and falls to RCCL (~4.85 ms/step eager incl. wait). Reinterpreting the bits
  (P14) is a candidate, unmeasured.
- **Traces**: CUDA-graph verify launches may carry no kernels in the profiler (1 of 20 here); eager comm time includes
  waits; py-spy attached during graph capture coincided once with an RCCL "invalid device pointer" crash.
- **`SGLANG_OPT_USE_TOPK_V2` is not read on the decode when the split knobs are on** (code read); the 9.3 ms
  `coop_topk` in the trace was the legacy path.
- **AgentX JSON `decode_dcp_size` reads 1 for DCP4 runs**; check the server args.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated:** P14 (float32 view of the int32 top-k pack), P16 (graph-safe aiter custom a2a), P19
  (fused rope/KV write under DCP), P20 (uncapped fused indexer prep), P22 (project-before-merge), P23 (FP8
  projections; accuracy decision first) - all code read only. MoE EP1 vs EP4 (one unswapped pair, open). Custom AR vs
  the AR + RMSNorm fusion not separated; a2a vs ag_rs latency unmeasured; no end-to-end ablation of any lever on the
  later cross-node PP4 stack; Variant A (index-K sharding) designed, not built; DCP4 PD graph-mode 40-concurrent
  sim-off gate pending; the DP2 x DCP2 graph-mode garbling not bisected; q-rep memory not reconciled.
- **When the conclusion could flip (inference):** per-request decode context < ~150K (split indexer loses);
  KV-bound decode (custom AR 14 GiB and q-rep post-pool headroom start to cost throughput); a checkpoint or loader that
  keeps kv_b BF16 (q-rep active without the env) or a model without a DSA-style indexer (split lever does not apply);
  a fabric or engine whose collectives are already IPC/custom kernels (Infera PR #209 (ATOM recipe analysis, second-hand) paths) shrinks the RCCL share.
- **If the levers stall:** step back to the layout. On GLM-5.2 DPA4 still beat DCP4 after all of them
  (`decode-dpa-vs-dcp`); alternatives: `dp2-dcp2-hybrid` (rejected here), DEP decode / P:D > 1
  (`shape-pd-ratio-instances`, untested), the non-DCP kernel overlay (`kf-decode-overlay`, engages only without DCP),
  decode prefix reuse (`context-resend-decode-radix`), index-K sharding (`dcp-memory-overheads`).
- **Cheap analysis before a GPU run on a new model:** read `dsa_indexer.py` (split path, `group.all_gather`),
  `parallel_state.py` (aiter all-gather dtype gate), `layers/dcp/comm.py` `dcp_a2a_lse_reduce`, `forward_mla_rocm.py`
  (`fused_fp8_bmm_rope_cat_and_cache_mla` gate `dcp_size == 1`, `_prepare_replicated_q_proj`) and
  `fused_allreduce_rmsnorm` with LSP/serena; search upstream for DSA DCP + PD, index-K sharding (sglang #42618, closed unmerged
  2026-10-27: a design reference), the q-rep BF16 draft (#46828), PR #44322 (merged 2026-10-28), and ATOM/Infera PR #209. Read one step trace (RCCL, indexer logits/top-k
  share), the startup lines (`prepared full-head Q weights for N MLA layers`, fused indexer `[1, 48]` decline), KV
  `max_total_num_tokens`, KV usage under load, and the real per-request decode context. Decisive / skip: indexer
  < ~25 % of busy time or context < ~150K -> skip the split; q-rep already on N > 0 layers -> skip KEEP_KV_B_BF16;
  KV usage near full -> price custom AR before running it.

## Mechanism (evidenced)

- Custom AR: with it on, the o_proj and MoE all-reduces go through aiter custom AR instead of RCCL, and it is the
  precondition of the aiter AR + RMSNorm fusion (`fused_allreduce_rmsnorm` returns None without `ca_comm`), which only
  applies when DP attention is off (code read). Which of the two gives the -3.5..-3.9 ms is not separated.
- q-rep: projects all heads locally from gathered `q_b` / `w_kc`, removing the per-layer Q all-gather
  (`[T, 16 heads, 576]` bf16, 18.4 KB x T per rank); requires BF16 `w_kc` (code read + startup log).
- Split indexer: each DCP rank scores the pages it owns (page j -> rank j % W) over the replicated index K, keeps a
  local top-2048 with scores, all-gathers (score, global position) and merges; exact because any global top-k token is
  in its owner's local top-k (code read + CPU tests + sim-off gates). The aiter paged-MQA logits kernel work scales
  with the owned context (code read), so the saving grows with context while the per-layer exchange cost is fixed.
- a2a backend: one all_to_all per layer carrying bf16 output + fp32 LSE vs two collectives with an fp32 reduce-scatter
  for ag_rs (code read; latency not measured).

## Sub-items

### Per-GPU work model (DCP4 vs DPA4), code read
Per verify step with T tokens on 4 GPUs: DP4/DCP1 attention sees T/4 tokens per GPU, DP1/DCP4 sees T. Replicated over
the attention group and therefore growing with the DCP degree: `fused_qkv_a` (q_a + kv_a latent) and the DSA indexer
(scores the whole context per query token, 21 layers). Equal across layouts: q_b / w_kc / w_vc (head-split), sparse
attention FLOPs and KV bytes, o_proj FLOPs, MoE. DCP-only: Q all-gather (when q-rep is inactive), one LSE a2a per
layer, top-k -> local-row remap. DCP removes DP imbalance (measured max/mean running per DP 1.41-1.54 on the DPA4
decode) and gives one shared KV pool. Which effect wins at a given batch was not derivable from code.

### Estimate before building (q-rep), inference
Q all-gather payload 1.77 / 2.65 / 3.5 MB at bs 16/24/32 (T = 6 x bs); from a 4-rank all-gather microbench (1.3 MB
44 us, 2.6 MB 70 us, 3.9 MB 94 us) ~52/70/87 us per layer, x78 = 4.1/5.5/6.8 ms per verify. Added compute +1.4-2.2 ms
(full-head q_b GEMM +0.8-1.0, bf16 absorb bmm +0.1-0.2, fused rope/cache off +0.4-0.8, w_vc bf16 +0.1-0.2). Net
estimate -2..-5 ms/step; measured -0.4..-1.7 ms. Memory estimate +6.5 GB/GPU (replicated q_b +5.23, w_kc_qrep +0.98,
kv_b fp8 -> bf16 +0.29).

### Split indexer: Variant A vs B and the break-even rule (method)
- Variant A = shard the index K like the latent (striped writes, per-rank pool, new index-K pack kernel for PD,
  token-granular transfer plan, host-pool change; ~3-4 days, high risk; capacity gain).
- Variant B = keep the replicated index K, split only the scoring, all-gather + exact merge (~1-1.5 days, medium risk,
  IndexShare keeps working, no capacity gain). Built B behind an env gate.
- Rule: (1) trace a decode step; build only if the indexer is >= ~25 % of busy GPU time (threshold arbitrary, ~2x the
  DPA4 share); (2) microbench the exchange: all-gather of `[2, rows, 2048]` int32 over 4 ranks, graph 31/44/56/70/94/
  120/145 us at rows 40/80/120/160/240/320/400, plus merge `torch.topk` 57-95 us -> 2.1-5.0 ms per step for 21 layers;
  (3) break-even = overhead / fraction removed (0.75 at W = 4): at ~160 rows overhead 2.8 ms -> indexer must exceed
  3.7 ms per verify. The trace showed ~25 ms -> B indicated, derived saving ~16 ms per verify (not end to end).
- What actually happened: the derived saving did not appear at 34K because of a fixed per-layer cost the estimate left
  out (next item); it appeared at 150-200K.

### Fixed per-layer cost of the split and the fixes
Code read of the torch Variant B: each of 21 layers repeats the owned page-table strided copy, owned lens (~10 ops),
unfused local top-k, pack (~12 ops), one RCCL all-gather (56-120 us at 120-320 rows), merge `torch.topk` over W x 2048
(59-84 us), positions -> slots (~8 ops): ~40 extra kernels per layer, ~840 per verify, matching the +6 ms at 34K
(eager trace: logits -1.81 ms/step, but copies/misc +4.9 and ~15 small elementwise kernels). Fixes, in order:
owned pages/lens once per forward (`6ffb90ae6b`: 150K parity, 34K still +5.5-6 ms); pack + merge fused in Triton
(`0347a6d47e`: merge 102 us/layer); radix select in four 8-bit histogram passes (`a6ea78e322` + `93034eba91`: merge
46 us/layer). The all-gather stays (~1.5-2.5 ms per step), so the floor is ~3 ms per step (estimate).

### ATOM (Infera PR #209) DCP decode patches, second-hand (published)
Same model and GPU, ATOM engine, decode TP4 + DCP4, MTP K3 forced AL 2.99: top-k exchange over aiter IPC all-gather
(1.3 MB/rank 54 -> 31 us, 24 per step); per-M Triton configs for the MLA absorbed bmm (graph 40: q-up 19.1 -> 8.4 us,
v-up 15.2 -> 8.1 us, ~-1.4 ms/step); aiter `alltoall_vec` custom all-to-all for the DCP merge, graph-capturable
(5.3 MB/rank 56 -> 34 us, -1.0..-1.6 ms/step); 27 tuned FP8 GEMM rows for M 144-240 (qkv_a M160 14.9 -> 11.5 us,
-0.9 ms/step at B33/B36); fused a2a + LSE combine + per-token FP8 quant (160 rows 44.7 -> 38.1 us/layer,
-0.56 ms/step). First five: step 42.77 -> ~40 ms (-6..-7 %) at B40, ~101K context. None reproduced on SGLang.

### Open SGLang candidates from the ATOM comparison (code read, unmeasured)
| Id | Candidate | Our measured/derived cost |
|---|---|---|
| P14 | `.view(torch.float32)` the int32 top-k pack before `group.all_gather` (or gather scores only) so it can take the aiter IPC all-gather | indexer all-gather 22 x 220.3 us = ~4.85 ms/step eager incl. wait |
| P16 | graph-safe buffers for the DCP a2a + aiter custom all-to-all | NCCL a2a 79 x 169.8 us = ~13.4 ms/step eager incl. wait |
| P19 | fused rope/cat/KV write under DCP (gate `dcp_size == 1`) | ~+3.0 ms eager unfused |
| P20 | fused indexer prep without the 48-row cap; one GEMM for `wk` + `weights_proj` | fused ~122 us/call vs unfused ~285 us/call (eager) |
| P22 | project-before-merge (W_V before the a2a: 256 instead of 512 per head) + fused combine | payload 2x is inference |
| P23 | FP8 absorb/projections (drop `KEEP_KV_B_BF16`, online FP8 linears) + tuned GEMM rows | accuracy decision first |

## Sources

- Pack-up dcp4-pd (2026-10-22): RESULT §2, §2.1, §3, §4, §5, §6 (E2 PD graph gates); HANDOFF_r5b §1-§3; RUN_BEST_DCP §2-§3; notes §12-§15;
  working_process Phase 5; patches README (split indexer, other fixes); design notes perf_knobs (K1, K2, ranking,
  RCCL levers), perf_layouts §2, qrep_bf16_kvb §1-§5, indexer_shard_option §0-§10.
- Decode bench ledger T7-T18 and mixed-run ledger "Custom-AR decode microbench" (2026-10-21/22).
- Pack-up dcp4-decode-gmu (2026-10-23): RESULTS (e7 custom AR probe), memory_map §1 and §3.
- Analysis atom-dynamo-vs-sglang (2026-10-23): REPORT §2.1, §2.4, §5.2, §5.3; kernel diff DPA4 vs DCP4 (2026-10-22).
- Patch inventory (2026-10-27): D14/D15/D18/D24/D30/D31, D22 draft body, DCP coordination comment.
- A teammate's DCP4 improvement plan (2026-10-23), §3-§5 (second-hand).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/keep-kv-b-bf16.patch` (unreleased historical overlay, diff or raw log).
