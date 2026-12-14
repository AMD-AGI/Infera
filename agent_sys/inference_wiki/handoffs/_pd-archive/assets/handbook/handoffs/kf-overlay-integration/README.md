# KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns

## Purpose

This is the parent of the six GLM-5.2 KernelForge (KF) campaign handoffs. It covers the part none of them owns: how a
kernel that won inside KF was put back into an **unmodified** SGLang server, how we checked that it really ran, what the
end-to-end (e2e) A/Bs showed, how it failed, and how the results were recorded in a catalog and taken upstream. It also
gives a side-by-side table of the six campaigns and compares the KF loop as it actually ran with agent_sys
example 03 (`03_kernelforge_one_kernel`).

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a
few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the
phase waits on KV transfer, admission, or the router (`pdx:decode`, node decode-bound-diagnosis).

Transferability: **[agnostic]** for the integration pattern (import-hook overlay, gates, self-check, fallback,
engagement audit, one-variable A/B, catalog record) and the KF-loop lessons; **[arch:DSA] [arch:MLA] [arch:MoE]
[arch:MTP]** and gfx950-specific for the kernels and their gates.

Takeaway for a new model (the numbers are GLM-5.2 priors, simulated MTP acceptance, single runs unless stated):
- The overlay was the **largest single decode lever** on GLM-5.2: **+18.9 %** on our PP4 prefill + DPA4 decode stack
  (ppda1 34,288 -> ppda2 40,780 tok/s/chip, TPOT 20.0 -> 14.2 ms) and **+8.0 %** on a reproduced teammate kit
  (llr3 37,743 -> llr5 40,777, decode step p50 70.1 -> 55.3 ms). A crossed same-node A/B (2 servers x A1/A2 = 4 benches per arm) gave TPOT
  mean 14.7-15.3 -> 11.2-11.3 ms (-24 %), p90 -32 %, score +1..+8 %. No end-to-end correctness run was done with the kernels.
- Of six campaigns, **three helped in e2e** (sparse MLA, indexer, MoE, measured only as a bundle), **one was neutral**
  (fused indexer: exact 1.36x op, -1.5 % e2e), **two lost or did not separate from noise** on the DCP decode layout (DCP
  indexer 2.39x on synthetic inputs, -5 % e2e; DCP sparse 1.69x op, within node spread).
- What decided e2e value was not the KF speedup: it was (1) the operator's **time share** in the live step,
  (2) whether the live **shapes and code path** reached the patched function (batch size, verify rows, row caps,
  built-in fast paths, DCP vs DPA, EP), (3) **engagement proof** from per-shape decision logs, and (4) validation on
  **real captured inputs** and in **every forward mode** that reaches the entry point. An ungated mode faulted the GPU.

## Tree position

- Parent: task package `kf_kernel_optimization` (kind `kernel_campaign_result`); handbook skill section
  "KernelForge optimization" of `pd-agentx-tuning`.
- Children (one per campaign): `handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-indexer`,
  `handoff:kf-campaign-moe-mxfp4`, `handoff:kf-campaign-fused-indexer`, `handoff:kf-campaign-dcp-sparse`,
  `handoff:kf-campaign-dcp-indexer`.
- Upstream inputs: `handoff:workset-glm52-decode` (the operator workset the campaigns consumed),
  `handoff:kernel-profiling-overview` / `handoff:profile-e2e-live-server` (where the time goes; engagement lines as a
  profile).
- Sibling at PD level: `pdx:kf-decode-overlay` (the same overlay as a PD tuning lever, with the TOPK_V2 and fused-indexer
  sub-items in full). This handoff does not repeat that node's sub-item tables; it adds the integration mechanics, the
  campaign overview, the KF loop as it ran, the catalog and the upstream route.

## How to run

`items/command` has the full sequence with placeholders (`${WORK}`, `${IMAGE}`, `${MODEL_DIR}`, `${KIT_DIR}`,
`${DECODE_NODE}`). The overlay code is in `items/code/overlay/` (logic unchanged; names follow the redacted catalog:
module `infera_kernels`, switches `INFERA_KERNEL_<K>`, log prefix `[infera-kernels]`; the historical runs used a
personal prefix). Treat the steps as guidance. The forward-mode gate, the engagement check and the correctness caveat
are the exceptions: they guard against GPU faults and against runs that silently test nothing.

### Decision guide: which route, which handoff

| situation on the new model | do this first | GLM-5.2 evidence |
|---|---|---|
| Not yet known which ops dominate the live step | profile the step at live shapes; rank ops by **time share x calls per step**, not step count | `handoff:kernel-profiling-overview`; fused indexer chosen by step share, ~1.4 % of the step, e2e invisible |
| An op dominates but you do not know its live shapes | convert per-rank running requests into verify-row buckets (rows = draft tokens x bs) from scheduler logs | live bs 4.6-5.4/rank (88-93 % of samples bs <= 8) vs campaigns tuned bs 8-14 |
| KF candidate exists, want an e2e number quickly | overlay route (this handoff): no engine edit, per-kernel switch, revert = unset switch | ppda2 +18.9 %, llr5 +8.0 % |
| Candidate must ship in an upstream-only image (InferenceX-style) | upstream PR route; re-engineer and re-validate every shape the dispatcher sends | sglang #47276, #47278 (open), both differ from the KF bytes |
| Decode uses a different parallel layout (DCP, EP) than the one tuned | check the call path first: a DPA-tuned overlay was a no-op on DCP | kda1/kdb1 27,062/27,051 vs 27,077/27,033 |
| Selection-type op (top-k, routing) | validate on **real captured inputs**, gate on exact sets | DCP indexer: 4/24 real calls hit the 8,192-candidate cap (0.20-0.28x), 10/24 calls 1-3 rows differ (raw replay output; the pack-up notes say 11) |
| Bandwidth-bound op (MoE weights stream) | ask KF for a roofline before spending more hours | MoE GEMMs at ~100 % of the measured stream ceiling, op <= ~1.10x left over the iter-8 incumbent (not consumed by the campaign) (`handoff:kf-campaign-moe-mxfp4`) |

| question | read |
|---|---|
| attention kernel with many short verify rows, graph-vs-eager timing trap | `handoff:kf-campaign-sparse-mla` |
| score-based gate for a top-k, gate calibration by perturbation | `handoff:kf-campaign-indexer` |
| oracle wrong in the workset (13 dB), roofline directive, steering a stalled campaign | `handoff:kf-campaign-moe-mxfp4` |
| built-in fast path pre-empts the patch, module moved between images, time-share arithmetic | `handoff:kf-campaign-fused-indexer` |
| layout-specific kernel (DCP split-K + LSE), integrated != best version | `handoff:kf-campaign-dcp-sparse` |
| synthetic-data overfit, real-input capture and replay | `handoff:kf-campaign-dcp-indexer` |

### Integration procedure (as done on GLM-5.2)

0. **Cheap analysis before any GPU hour.** (a) Confirm the leg is step-bound (`pdx:decode`, node decode-bound-diagnosis).
   (b) Code-read (LSP/serena) the production call path of each target: the symbol the engine actually calls at run
   time (module attribute vs a name bound by `from ... import`), every **dispatcher above it** that can pre-empt it
   (GLM-5.2: `Indexer.forward_cuda` sends DECODE/TARGET_VERIFY with rows <= 48 to `Gfx950FusedIndexer` and returns
   before `_get_topk_paged`), **row caps**, env flags that switch paths (`SGLANG_OPT_USE_TOPK_V2`,
   `SGLANG_DSA_FUSE_TOPK`), and **every forward mode** that reaches the entry (DECODE, TARGET_VERIFY, DRAFT_EXTEND,
   prefill-time batches). (c) From the reference run's scheduler log, the live per-rank batch distribution -> which
   shape buckets each kernel must cover. If the patched ops are a small time share or the live shapes fall outside
   every candidate's validated range, the e2e run is unlikely to separate from noise; the fused-indexer arithmetic
   (~0.027 ms x 21 layers ~ 0.57 ms per ~40 ms step, ~1.4 % vs ~3 % spread, at 6 rows per request) predicted that
   no gain would be measurable; the -1.5 % regression at llr42 (K3, 4 rows per request) is unexplained.
1. **Port the candidate to the serving image.** Library layouts move between images: on v0.5.22,
   `q8kv8_topk_length_from_indices` moved to `sglang.kernels.ops.attention.metadata`; the MoE runner gained
   `AiterRunnerInput.output` (MORI arena) and `AiterMoeQuantInfo.fp8_activations`, so the MoE gate checks them;
   `Gfx950FusedIndexer` lives in a different module before upstream 693d333. Keep the KF version id and the integrated
   version id separate (the sparse overlay file differs in bytes from KF iter14 because of the import adaptation).
2. **Kernel A/B inside the serving image, no server** (~10 min, 1 GPU): the same patched entry point timed under
   CUDA-graph replay with `FORCE_ORIG=True` (production) vs `False` (candidate) on the workset cases, plus correctness
   per case (kbench; `handoff:kf-campaign-indexer` has `items/code/integration/kbench.py`). GLM-5.2 v0.5.22 image:
   sparse 3.13-3.48x, indexer 2.77-3.65x (identical top-k sets), MoE 1.09-1.13x (46-52 dB vs production).
3. **Write one patch per kernel** in the overlay (`items/code/overlay/infera_kernels/__init__.py`, mechanism below):
   gate = the validated envelope (shapes, dtypes, parallel layout, env flags, **forward mode**), else the original;
   `_guard` fallback; one live CHECK on the first eligible eager call; a decision log line per (gate, rows).
4. **Harness hook-in = one variable.** On the decode leg only: mount the overlay dir read-only, put it first on
   `PYTHONPATH`, set the switches (`INFERA_KERNEL_SPARSE/INDEXER/MOE=1`) and, for the KF top-k,
   `SGLANG_OPT_USE_TOPK_V2=false`. A dryrun of the launch command diffed against the reference must show exactly the
   mount + `PYTHONPATH` + switches (GLM-5.2: "overlay mount + 4 env vars").
5. **Engagement audit after start, per rank** (commands in `items/command`): `installed: [...]` once per process,
   `patched <symbol>` per target, `<kernel> rows=N -> KF|orig` per shape (tagged `(capture)` when decided during CUDA
   graph capture: the captured graph replays that decision), `CHECK ...` values, and zero `RAISED` / `PATCH FAILED`.
   The prefill leg must show zero lines. If a target has no `-> KF` line, the round is a replicate, not a test (llr22).
6. **e2e A/B.** Same harness, same node (or crossed over two nodes), fresh round names, A1 (fresh) + A2 (warm) benches.
   Read score, qps, TPOT mean/p90, **decode step p50**, per-rank running requests, TTFT, and ISL mean (closed-loop mix
   drift was +2.8..+5.1 % with the overlay). Noise: C80 cross-node ~+-0.9 %; same-node C56 run/node spread ~3 %.
7. **Map engagement to live shapes** (decision lines x batch histogram) to know which kernel served which share of
   calls. GLM-5.2 DPA C56: sparse KF on every verify row count seen (6..144), MoE KF for gathered M 120..432, indexer KF
   only at rows 60..120.
8. **Decide.** Keep if the step p50 falls and score/qps rise beyond the noise band; reject if the step does not fall
   even when the op is faster in isolation (llr42). Before calling a stack deliverable, run a real-acceptance
   correctness check (accept length + an accuracy eval that exercises the op; gsm8k barely exercises DSA because
   contexts < 2048 select every token).
9. **Record** a run in the kernel catalog (exact kernel and adapter versions, both environments, activation evidence,
   confounders, `reproducibility.missing`), then choose the upstream route (section "Upstreaming").

## Result

All e2e: AgentX closed loop, 3600 s per bench, score = total tok/s per GPU (tok/s/chip), **simulated MTP acceptance**
(3.61 at EAGLE 5/1/6, 2.99 at EAGLE 3/1/4): speed only, no correctness claim. Full rows: `items/result/e2e_ab.csv`.

### e2e A/B of the overlay

| run (label) | change | reference | value | delta | conc | layout | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| ppda2 | ppda1 (PP4 prefill + DPA4 decode, our harness) + SPARSE/INDEXER/MOE, TOPK_V2=false | ppda1 34,288 | 40,780; TPOT 20.0 -> 14.2 ms; qps 2.372 -> 2.684; ISL 114.7k -> 120.6k; TTFT p50 4.12 -> 4.79 s | **+18.9 %** | 80 | cross-node, PP4xTP1 -> TP4/DP4 DPA, EAGLE 5/1/6 | 2026-10-23 | kept | experiment, single run |
| llr5 | llr3 (reproduced teammate kit) + overlay; kit TOPK_V2=true so the KF top-k was bypassed | llr3 37,743 | 40,777; TPOT 19.8 -> 16.5 ms; step p50 70.1 -> 55.3 ms; qps 2.574 -> 2.707; ISL 116.4k -> 119.6k | **+8.0 %** | 80 | same layout, teammate kit | 2026-10-24 | kept | experiment, single run |
| llr7 | llr6 (llr5 + decode custom AR) + decode TOPK_V2=false (KF top-k engages) | llr6 40,937 | 41,679; TPOT 15.7 -> 15.4 ms; step p50 52.9 -> 50.5 ms | +1.8 % | 80 | same | 2026-10-24 | kept | experiment, single run |
| kfb1/kfb2 vs kfa1/kfa2 | overlay on vs off, 2 benches x 2 nodes per arm, crossed | off 24,190 / 25,336 / 24,267 / 24,991; TPOT 15.31 / 14.69 / 15.10 / 15.05 | on 25,529 / 25,763 / 25,850 / 26,180; TPOT 11.29 / 11.19 / 11.33 / 11.34; TPOT p90 18.79-19.45 -> 12.82-13.02 | TPOT -24 %, p90 -32 %, score +1..+8 % | 56 | same-node P4D4, DPA prefill + DPA decode (HIP IPC), v0.5.22 | 2026-10-23 | kept | experiment, 4 benches per arm |
| kdb1 vs kda1 | DPA overlay on a DCP4 decode | 27,062 / 27,051; TPOT 19.44 / 19.26 | 27,077 / 27,033; TPOT 19.38 / 19.26 | ~0 | 56 | same-node, DCP4 decode | 2026-10-23 | neutral (kernels not on the DCP path) | experiment |
| kdc1 vs kda1 | DCP_SPARSE + DCP_INDEXER (same node) | TPOT 19.44 / 19.26, 27.06k | TPOT 21.33 / 21.13, 25.6k | -5 % score | 56 | DCP4 | 2026-10-23..25 | rejected | experiment |
| kde1 / kdg1 | DCP indexer only / DCP sparse only (kdg1 on another node) | TPOT 19.44 / 19.26 | 21.51 (A1 only, recomputed from raw records) / 18.92 / 18.82 | indexer is the regression; sparse -2.5 % TPOT inside ~3 % node spread | 56 | DCP4 | 2026-10-23..25 | rejected / open | experiment |
| kfc1 vs kfb3 | + FUSED_INDEXER (iter4) on the DPA bundle, different nodes | TPOT 11.17 / 11.29 | TPOT 11.25 / 11.25 | no measurable change | 56 | same-node DPA | 2026-10-23..25 | neutral | experiment |
| llr22 | + FUSED_INDEXER, target module absent in that image | llr21r 43,716 | 43,497; 0 decision lines | n/a | 80 | PD 4+4 | 2026-10-25 | void (silent no-op) | experiment + log read |
| llr42 | + FUSED_INDEXER with module-path alias; rows 4..48 -> KF, CHECK 48/48 | llr37/llr37r mean 48,408 | 47,674; step p50 42.4 -> 43.1 ms | -1.5 % | 104 | PD 4+4, EAGLE 3/1/4 | 2026-10-27 | rejected (single run) | experiment |

Labels: ppda = our PP4 prefill + DPA4 decode series; llr = the reproduction of a teammate's 4+4 kit (llr37 = the best
stack at the time); kfa/kfb/kfc and kda..kdg = same-node A/B rounds of the KF workstream (a = off, b = on DPA bundle,
c/d.. = DCP and fused-indexer variants).

Not established: per-kernel attribution of any bundle gain (the post-KF decode profile was dropped on purpose: no
suitable machine and no validated method); why ppda2 (+18.9 %) gained more than llr5 (+8.0 %) (known differences:
different base and router, KF top-k live only in ppda2, decode memory settings); why TTFT p50 rose with the overlay in
every A/B (same-node +1.0..1.8 s; ppda2 4.12 -> 4.79 s).

### The six campaigns side by side

Details, iterations and lessons live in each child handoff; this is the comparison (`items/result/campaigns.csv`).

| campaign (handoff) | production target | decode layout | fellow / gate | KF input data | KF best (iter) | integrated version | kernel A/B in serving image | e2e outcome | status |
|---|---|---|---|---|---|---|---|---|---|
| `kf-campaign-sparse-mla` | `triton_sparse_mla_fwd`, 78 calls per verify | DPA | triton / SNR 25 dB (production itself 26.5-27 dB) | workset blobs, bs 8/10/12/14 | 3.165x (14), 0.1151 -> 0.0325 ms | iter14 64fbeaa2 + import adaptation | 3.13-3.48x | part of the DPA bundle (TPOT -24 %; +18.9 % / +8.0 %); upstream #47278 alone: median ITL 9.97-10.00 -> 8.80-8.84 ms | kept |
| `kf-campaign-indexer` | gluon paged-MQA logits + sgl-kernel top-k (`_get_topk_paged`, rows > 48) | DPA | triton / 60 dB score-based (30 dB admits recall ~0.85) | workset blobs, 34,787-page pool | 3.153x (15), 0.4665 -> 0.1352 ms | iter15 c2cacf5f | 2.77-3.65x, identical sets | bundle; engaged only at rows 60..120; KF top-k needs TOPK_V2=false (llr7 +1.8 %) | kept |
| `kf-campaign-moe-mxfp4` | aiter `fused_moe` a4w4 FlyDSL, EP1 | DPA | flydsl / 30 dB (after fixing the workset oracle: 13 dB -> bit-exact) | workset routing + random activations | 1.105x (14), 0.236 -> 0.213 ms | iter14 9cd51e60 | 1.09-1.13x, 46-52 dB | bundle; KF for M 120..432 | kept (roofline: <= ~1.10x left) |
| `kf-campaign-fused-indexer` | `Gfx950FusedIndexer.run` (4 HIP kernels, rows <= 48) | DPA | hip / exact sets + K-write bytes | synthetic in driver | 1.40x (10, 8dcc5a1) | iter4 1748c11c (1.33x KF, 1.36x in image) | 0.1036 -> 0.0762 ms, exact | kfc1 neutral; llr22 no-op; llr42 -1.5 %; upstream #47276 re-engineered: ITL 5.06-5.10 -> 4.96-5.00 ms | neutral |
| `kf-campaign-dcp-sparse` | `triton_sparse_mla_decode_splitk` + LSE | DCP4 | triton / 30 dB + LSE <= 0.05 | synthetic (owned ~512 of 2048 slots, bs 24..64) | 1.691x (8, cabd158e) | iter5 6af13db6 (1.639x) | 0.0635 -> 0.0385 ms weighted | kdg1 TPOT -2.5 %, other node, inside spread | open |
| `kf-campaign-dcp-indexer` | `Indexer._dcp_split_decode_topk` (logits + local top-k + pack/merge) | DCP4 | triton / exact slot sets | synthetic (median 89k, p90 283k ctx) | 2.389x (4, 09f754e5) | iter4 | 0.332 -> 0.141 ms synthetic; real inputs: 20/24 calls 1.36-2.35x, 4/24 calls 0.20-0.28x (slow exact fallback), 10/24 calls inexact (raw replay output; the pack-up notes say 11) | kde1 TPOT +10.6 %; kdc1 -5 % score | rejected |

Patterns across the six (each traced to a child): the three kept kernels were tuned on workset data at bs 8-14 while
the live DPA decode ran bs ~5; they engaged at those shapes anyway (per-kernel contribution not measured); the two DCP campaigns used synthetic shapes because
no DCP workset existed, and synthetic data hid the selector cap; in two of six the integrated version is not the best
version; three campaigns ended by infrastructure, not by convergence (DCP pair: three consecutive KF orchestration
errors; fused indexer: lent-node job end).

### Upstreaming (2026-10-29, sglang main 2a6c204570)

| PR (open as of 2026-11-02) | what changed vs the KF candidate | evidence on the PR code |
|---|---|---|
| #47276 gfx950 fused indexer logits + top-k for MTP verify rows | KF's per-row logits kernel was **slower than main at 30-48 rows** (48 rows: 129 vs 79 us; KF had measured only 12/24 rows) -> PR keeps main's kernel and adds two variants chosen on the host; grouping needs rows-per-request = `rows // batch_size` on TARGET_VERIFY (first port never grouped: ~2 % slower e2e while the kernel bench said 1.36x); grouping compiled for 6 rows per request only | slot sets + K bytes == main and == KF; unit tests 7/7; TP8 120k conc 8 median ITL 4.96-5.00 vs 5.06-5.10 ms |
| #47278 triton sparse MLA split-K decode plan, 64-head fp8 | KF stored split-K partials in fp8 (~5 dB SNR loss) -> bf16 (37-38 dB, ~8 % slower than KF, 2.4-3.2x vs main); a 3-way merge with main (#44322) put main's `STORE_LSE` epilogue into KF's new reduce kernel, the wrong function (moved by hand) | unit tests 22/22; DPA8 32k conc 64 median ITL 8.80-8.84 vs 9.97-10.00 ms; gsm8k 0.941 vs 0.942 (3 servers each) |

Recorded for the next PRs (indexer logits + top-k, MoE): the KF top-k **silently drops candidates above CAND = 8192**
(no overflow detection, no fallback), tie-breaking is non-deterministic (atomic order; sets stay valid top-k), it beats
the default v2 top-k only at >= 72 rows (2x), and it engages only with `SGLANG_OPT_USE_TOPK_V2=false` while upstream
defaults to v2; the MoE entry hard-codes GLM-5.2 (257 experts, top-k 9, H 6144, MXFP4 per_1x32), so the gate must be
explicit. Validation method used: overlay the PR files onto a public image and adapt only import paths; alternate main
and PR with a fresh server each, >= 2 servers per arm (a single run each misled once); in-server kernel times from a
torch profile of an eager server (rocprofv3 broke CUDA-graph capture of this server).

## Environment

- Hardware: AMD Instinct MI355X (gfx950, 288 GB HBM, 256 MB MALL), 8-GPU nodes. KF campaigns: 1 GPU each, three in
  parallel on one lent `<tuning-node>`. Kernel A/B: 1 GPU, no server. Same-node e2e: prefill GPU0-3, decode GPU4-7
  (HIP IPC KV). Cross-node e2e: `<prefill-node> -> <decode-node>`, 4 + 4 GPUs, Mooncake RDMA.
- Node map for the same-node rounds, shared by every KF handoff (node identity is the main confounder, ~3 % spread):
  `node-A` = kfa1, kfb2, kdb1; `node-B` = kfa2, kfb1, kda1, kdc1, kde1; `node-C` = kfb3, kdg1; `node-D` = kfc1, kdf1.
  `node-E` = the upstream-PR single-server runs on another cluster; `<kf-node*>` = KF campaign nodes.
- Campaign image: public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (ROCm 7.2, torch 2.9.1+rocm7.2,
  triton 3.7.0, sglang 11bfd868, aiter e7d2453) + KernelForge f107746 pip-installed.
- Serving image `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches (DCP-branch overlay commit 93034eba91 for the
  kf/kd and ppda rounds, aiter 2bb549102 read in that image; `0.5.22.dev20261018+g8dee3f6bdb` for the llr rounds, aiter
  commit not recorded). The overlay was written
  for sglang v0.5.21 (11bfd868) call signatures; on v0.5.22 the hooked signatures held, the sparse candidate's import was adapted, and the MoE gate gained the v0.5.22-only fields (`output`, `fp8_activations`).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`): 78 layers, DSA sparse attention (top-k 2048, index page 64, indexer on 21
  layers), MoE 257 experts top-9 hidden 6144, EAGLE MTP.
- Upstream validation: public `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` with the PR files overlaid.
- Details: `items/env/environment.md`.

## Watch out

- **No correctness claim.** All e2e numbers use simulated acceptance. Live CHECKs cover one call per kernel per
  process (llr7 values: sparse 100 dB / maxabs 0 at rows 384; MoE 51.3-52.4 dB at M 432; indexer logits maxabs ~5e-7..1e-6,
  not bit-exact; top-k 120/120 identical sets). The overlay is part of a 48k stack that garbles under real acceptance
  (second-hand, a teammate's bisect; not attributed to or cleared from the overlay).
- **Forward-mode envelope (GPU fault).** On a single bring-up server, the KF top-k was called by a non-verify
  (prefill-time) batch with rows = 82 and the GPU took a memory access fault: the KF top-k indexes `page_table_1` by
  row, which is row-expanded only on TARGET_VERIFY. An earlier all-kernel server hung (3 GPUs at 100 %, schedulers
  waiting in `graph_variants.select`); same cause suspected, not proven. Fix: mode wrappers + `page_table_1.shape[0] == rows`.
  Gate on mode, not only on shape. Note the `DCP_SPARSE` gate in this overlay has **no** mode check (it relies on
  `return_lse` + `lengths`, which only the DCP decode path passes).
- **Silent no-ops** (each looked like a run): TOPK_V2=true in the kit (`v2=True -> orig`); built-in fused path for
  rows <= 48; module moved between images (llr22); KF row cap 128; DPA kernels on a DCP decode; EP4 MoE has an
  expert mask and falls outside the EP1 gate. A switch is not an engagement.
- **Python hooks do not run under CUDA-graph replay.** Gate decisions and CHECKs happen during warm-up/capture; the
  replayed graph repeats them. Input capture (dump hook) needs `--disable-cuda-graph`, so a capture round's speed is
  not a perf number (TPOT ~56 ms).
- **Validated shapes != deployed shapes.** Campaigns tuned K5 rows (6 x bs, bs 8-14); the live DPA decode ran bs ~5
  and the final stack K3 (4 x bs). The upstream fused-indexer grouping is compiled for 6 rows per request only.
- **Image drift** silently changes symbols, fields and module paths; re-run the in-image kernel A/B after any image change.
- **Overlay shadows `sitecustomize`.** It must exec the distribution's file first or image-level setup disappears
  (path hard-coded to the image's Python 3.10 location).
- **Two servers initialising at once on one node**: the second `ncclCommInitRank` failed; start sequentially (cause open).
- **Harness**: an env file exported the shared harness variable, so the shared (unfixed) audit ran; private chains
  reset it. Prove one-variable-ness with a dryrun diff, not by reading the env file.
- Not allowed in an upstream-image-only publication; the deliverable route is an upstream PR.
- Full list: `items/watchout`.

## Mechanism (evidenced)

Code read of `items/code/overlay/` (the copy used for the kf/kd rounds; the PD llr overlay had the same structure):

- `sitecustomize.py` (first on `PYTHONPATH` in every Python process of the container) execs the distribution's
  `sitecustomize.py`, then imports the overlay and calls `install()` only if a switch is on.
- `install()` inserts a `sys.meta_path` finder. For each target module name it wraps the real loader; after the real
  `exec_module` it runs the patch functions, each in `try` so a failure logs `PATCH FAILED` and leaves the original.
  Patching right after import replaces the module attribute before later `from ... import` statements bind the name.
- Forward mode: `DeepseekSparseAttnBackend.forward_{extend,decode}` and `Indexer._get_topk_paged` are wrapped to set a
  thread-local flag from `forward_batch.forward_mode.is_target_verify()`; sparse, indexer and DCP-indexer gates read it.
- Every patched function: `ok = <gate>`; log `<kernel> rows=N ... -> KF|orig` once per (ok, rows); if not ok call the
  original; else run the candidate under `_guard` (exception -> log `RAISED`, add the kernel to `_disabled` for the
  process, run the original). The first eligible call **not under stream capture** also runs the original and logs
  `CHECK` (SNR, maxabs, or identical-set count); a failing CHECK is logged, never raised. `FORCE_ORIG` routes every call
  to the original (in-process A/B). Candidate modules load lazily from the overlay dir.

| switch | patched symbol | gate (else original) |
|---|---|---|
| `INFERA_KERNEL_SPARSE` | `triton_sparse_mla_fwd` | TARGET_VERIFY; rows <= 512 (`INFERA_KERNEL_SPARSE_MAX_ROWS`); 64 heads; d_v 512; no `topk_length` |
| `INFERA_KERNEL_INDEXER` | `dsa_indexer.aiter_paged_mqa_logits` | TARGET_VERIFY; preshuffle; kv block 64; rows <= 128; 3-D q; tables and seq_lens have `rows` rows |
| `INFERA_KERNEL_INDEXER` | `DSATopKBackend.topk_transform` | TARGET_VERIFY; `SGLANG_DSA_FUSE_TOPK` on; sgl-kernel backend; **not** `should_use_topk_v2()`; PAGED; top-k 2048; rows <= 128; no row_starts / batch_idx_list; `page_table_1.shape[0] == rows` |
| `INFERA_KERNEL_MOE` | `AiterRunnerCore.run` | M 97..455; hidden 6144 2-byte dtype; PER_1X32; no expert mask (EP1); no extra scales/biases/pads/kwargs; silu; no swiglu limit; sorting policy 2; 257 experts; top-k 9; no MORI output arena; no fp8 activations |
| `INFERA_KERNEL_FUSED_INDEXER` | `Gfx950FusedIndexer.run` | weights present; `seqlens is row_ends`; workspace present (module path: newer layout only in this copy; alias for older images in `handoff:kf-campaign-fused-indexer`) |
| `INFERA_KERNEL_DCP_SPARSE` | `triton_sparse_mla_decode_splitk` | `return_lse` and `lengths` given; 64 heads; d_v 512; no kv_splits; 2048 indices |
| `INFERA_KERNEL_DCP_INDEXER` | `Indexer._dcp_split_decode_topk` | TARGET_VERIFY; page 64; DCP world 4; top-k 2048; FUSE_TOPK and DCP split-indexer Triton flags on; int32 lens |
| `INFERA_KERNEL_DUMP_DCP_IDX=<dir>` | `Indexer._dcp_split_decode_topk` (wrap) | capture only: DCP rank 0, one layer, every N-th eager verify call, plus that layer's index-K pool |
| `INFERA_KERNEL_CHECK` (default 1) | all | 0 disables the live comparisons |

## The KF loop as it actually ran (vs agent_sys example 03)

| aspect | example 03 (`03_kernelforge_one_kernel`) | GLM-5.2 as it ran | for a new model |
|---|---|---|---|
| input | one-operator workset with protected correctness/perf scripts and a recorded baseline | phase-2 workset (13 definitions / 80 workloads, batch model N(9, 5/3)) -> hand-built task dir per op: production kernel copied verbatim + `.pristine.py`, `driver.py`, KF `graph_harness.py`, `program.md`, `data/`, `campaign.env` | prove pristine == production first-hand (bitwise / set-equal) before launching |
| workspace | engine tree copied (~150 MB), harvests `engine.patch` | small standalone task repo per op (own git repo, pristine commit first); integration separate | task repos allowed 6 campaigns, NFS resume, reuse across images |
| baseline | workset's recorded baseline; abort on premise mismatch | KF re-baselined in the target image; cross-checked with in-model per-call anchors (sparse matched; MoE 235 vs 188-199 us, documented unexplained) | anchor every driver baseline to the live profile per call |
| correctness | trust the workset's tests | gates calibrated per op: sparse 25 dB (production 26.5-27), indexer 60 dB by perturbation, exact sets for selectors; the workset MoE oracle was wrong (13 dB) and was fixed | measure the incumbent's precision; for selection ops gate on sets; then real captured inputs |
| timing | workset harness re-measure (`check_speedup_substantiated`) | CUDA-graph replay over rotating pools > 256 MB MALL; an eager independent check said 1.35-1.74x vs KF 2.02x until timing mode was isolated (graph 3.1-3.6x vs eager 1.07-1.42x) | re-measure in the production execution mode and say which |
| budget | 1 h floor; > 2 h enables profiling-driven analysis | 6-8 h per campaign, 10-20 min per iteration, bests at iterations 4-15; most gain in one uninterrupted ~6 h window | budget hours; make progress preemption-tolerant |
| infrastructure | single host run | preemptible lent nodes: watcher resumes every 5 min, job-bound guard + in-container watchdog, stash only when no live lock, `FORCE_RESUME=1` after KF exits 0 on 3 orchestration errors, explicit `--model` | see `handoff:kf-campaign-moe-mxfp4` / `-indexer` traps |
| steering | none | `run_state.json` directive + `stall.no_improvement_iters = 3` forces a supervisor review (MoE: structural directive -> 1.097x; roofline directive -> report) | ask for a roofline before more hours on a bandwidth-bound op |
| "done" | validated kernel + patch | validated kernel is the start: in-image kernel A/B, overlay with gates, engagement audit, one-variable e2e, real-input replay, catalog record, upstream re-engineering | success = step time falls in the live deployment |

## Catalog / registry

The six campaigns, every kept iteration (as versions with parents and campaign provenance), the overlay
(integration, activation, rollback), four environments and ~80 run records (KF microbench, real-input replay, e2e)
were imported into an Infera `agent_sys/kernel_registry` catalog (Infera PR #221, open as of 2026-11-02). Format:
`kernels/<name>/kernel.json` (original, naive reference, versions, integration), `environments/<name>.json`,
`runs/<name>.json` (microbench or e2e; correctness scope, `comparison.confounders`, `activation`,
`reproducibility.missing`), `payloads/`. CLI: `kernel-registry init | validate | history [--json] | file | capture-env`.
Rules worth copying: keep the integrated version id separate from the campaign best; a bundle's e2e gain is never
credited to one kernel; history keeps failed, confounded and incomplete runs. A redacted publishable derivative renames
the overlay (`infera_kernels`, `INFERA_KERNEL_*`) and states that historical passes do not validate the redacted bytes:
target-GPU revalidation is required before reuse. All imported runs are `reproducibility: incomplete` (missing package
inventories, per-run driver/OS, checkpoint identity, original image source digests); capture these at run time.

## Open directions

GLM-5.2 numbers are priors. Not tried or not isolated:
- Per-kernel in-model attribution of the bundle gain (a post-KF decode-step profile, or single-switch e2e rounds:
  `INFERA_KERNEL_MOE` alone, `INFERA_KERNEL_INDEXER` alone); why ppda2 gained more than llr5; the TTFT p50 rise.
- Real-acceptance correctness with the overlay on (accept length + an eval that exercises DSA at long context).
- Re-validation at the deployed shapes: K3 rows (4 x bs), live bs ~5, indexer rows > 128 (original today).
- Fused-indexer iter10 8dcc5a1 (1.40x) never integrated; DCP tasks rebuilt on the captured real inputs with a bounded
  selector worst case; EP8 MoE (EP4 excluded); the KF top-k vs TOPK_V2=true on the PD decode.
- Shapes that could flip the conclusion on a new model: a decode that is not step-bound; a different verify-row
  distribution that moves calls between a built-in fast path, the candidate and the original; a DCP or EP layout that
  routes around the tuned kernel; an image with its own faster path.
- If the lever stalls: structural options at PD level (`pdx:decode-dpa-vs-dcp`, `pdx:mtp-depth`,
  `pdx:decode-max-running-graph-bs`), GEMM retune for the non-KF ops (`handoff:gemm-retune-decode`), or the upstream
  route for a kernel that already proved itself.
- Cheap analysis before a GPU run: code-read the dispatchers above each target (LSP/serena: `Indexer.forward_cuda`,
  `_get_topk_paged`, `DSATopKBackend.topk_transform` / `should_use_topk_v2`, `DeepseekSparseAttnBackend.forward_decode`,
  `AiterRunnerCore.run`); search upstream issues/PRs for the same op (GLM-5.2 examples: sglang #36714 fused top-k,
  #30506 ROCm TOPK_V2 default, #45307 overlapping MTP-row KV sharing, #44322 DCP LSE, #45112 module move); read the
  scheduler log for per-rank batch buckets and the overlay's decision lines from a short smoke. Concrete searches:
  `gh search prs --repo sgl-project/sglang "<op name> gfx950"`, `gh search prs --repo sgl-project/sglang "TOPK_V2"`,
  `gh pr list -R sgl-project/sglang --search "<op file name> in:title,body" --state all`, and the same op name in
  ROCm/aiter (a logits kernel's natural home there is `aiter/ops/triton/gluon/`). If the patched ops'
  share times the expected op speedup is below the run spread, the e2e round will not decide anything.

## Related

- Children: `handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-indexer`, `handoff:kf-campaign-moe-mxfp4`,
  `handoff:kf-campaign-fused-indexer`, `handoff:kf-campaign-dcp-sparse`, `handoff:kf-campaign-dcp-indexer`.
- Inputs: `handoff:workset-glm52-decode`, `handoff:kernel-profiling-overview`, `handoff:profile-e2e-live-server`,
  `handoff:tool-inprocess-step-bench`; other levers: `handoff:gemm-retune-decode`, `handoff:gemm-retune-prefill-bucketed`.
- PD-AgentX: `pdx:kf-decode-overlay`, `pdx:kernels`, `pdx:tools` (node kernel-overlay-tool), `pdx:decode-step-anatomy`,
  `pdx:measurement-discipline` (node live-config-verification), `pdx:decode` (node decode-bound-diagnosis), `pdx:decode-dpa-vs-dcp`, `pdx:sim-acceptance-waiver`.

## Sources

- Overlay source (kf/kd rounds): `sitecustomize.py`, overlay `__init__.py` (header, gates, import hook); kernel A/B
  script `kbench` and its v0.5.22 log.
- Kernel-team pack-up kf-decode-kernels-e2e (2026-10-23): README, notes §1-§11, REPRODUCE, `results/summary.tsv`,
  `kf_engagement`, `decode_bs_distribution`.
- Kernel-team pack-up kf-dcp-and-fused-indexer (2026-10-25): README, notes, `summary.tsv`, `dcp_indexer_realdata`.
- PD pack-ups ppda-pp4-dpa4-kf (2026-10-23) and llrepro-kf-ar-topk (2026-10-24) via `pdx:kf-decode-overlay` Result table;
  llrepro-garblefree-sweep (2026-10-28) for llr42.
- KF workspace index, campaign `forge_result.json` / `experience.jsonl`, task `program.md` / `campaign.env`.
- Upstream PR notes and analysis (2026-10-29); `gh pr view` 47276, 47278 (sgl-project/sglang) and 221 (AMD-AGI/Infera),
  all OPEN on 2026-11-02.
- Kernel registry README, format, catalog EVIDENCE, REDACTION, integrate-e2e reference.
- agent_sys example 03 README and optimize-kernel task readme.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/overlay/infera_kernels/__init__.py.txt`](items/code/overlay/infera_kernels/__init__.py.txt)
