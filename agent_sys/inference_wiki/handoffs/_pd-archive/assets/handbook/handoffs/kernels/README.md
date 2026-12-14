# Kernels and kernel configs

## Purpose

This is the overview handoff of the kernel branch of the PD-AgentX tuning tree: decode-kernel overlays, the
sparse-attention backend choice, GEMM / bmm config tuning, attention micro-kernels, and the two methods that make any of
that measurable (kernel attribution under CUDA/HIP graphs, and the A/B protocol for a kernel change). Its children
hold the three big items; five smaller items are written inline below (section "Sub-items").

When it applies: after topology, router, memory and speculative-decoding settings are settled and one leg is
step-bound, i.e. its GPU is busy inside the forward (for GLM-5.2 at C96: the decode leg, GPU ~100 % busy and KV
usage ~0.90; in a separate decode-bench profile the EAGLE TARGET_VERIFY forward was 94.9 % of decode kernel time).
Kernel work does not help a leg that waits on KV transfer, admission or the router. The
exception is the attention-backend flag, which is a cheap launch-time choice and should be A/B'd early.

Transferability: **[specific tools, agnostic workflow]**. The kernels (a kernel team's generated decode kernels (KF) for
GLM-5.2 MXFP4 shapes on gfx950), the aiter csv format, the Triton AMD 2 GiB rule and the DSA backend names are
specific to GLM-5.2 / MI355X / ROCm SGLang. The workflow transfers to any model: rank kernels in the deployment's own
graph mode, map the live batch-size distribution to kernel shapes, deliver kernels as decode-only runtime overlays or
data files, verify engagement per shape and per forward mode, and keep a change only if the decode step p50 of a real
run falls.

Takeaway for a new model: in the GLM-5.2 runs listed below (an observation over a handful of runs, not a law), every
decode-kernel change that was kept lowered the decode step p50 (llr3 -> llr5 70.1 -> 55.3 ms; llr6 -> llr7
52.9 -> 50.5 ms; llr29 -> llr32 43.3 -> 42.1 ms, the last one inside the score noise), and every change that did not
lower it was neutral or lost, however fast the kernel was in isolation (MLA bmm per-M configs x1.2-2.9 in a
microbench -> llr28 step p50 55.3 -> 55.4 ms, neutral; fused indexer 1.36x per op -> llr42 42.4 -> 43.1 ms, -1.5 %).
A falling step p50 alone was not sufficient either (csv #2: 42.75 -> 42.3 ms, score -0.2 %, neutral).
The largest single lever of the branch was model-specific decode kernels at the real verify row counts (+18.9 % on our
PP4+DPA4 stack, +8.0 % on the reproduced teammate kit, simulated acceptance, no correctness run with them). The
cheapest lever was the DSA attention backend flag (triton instead of tilelang: +5.94 % total tok/s/GPU in a teammate's
two-node P8D8 run, second-hand, single run). GEMM retuning from the live fallback log was cheap and small (+0.9 %, inside noise). Run
labels: `ppda1/ppda2` = our PP4 prefill + DPA4 decode stack without/with the overlay; `llrN` = runs on the reproduced
teammate 4+4 kit (llr37 = the best stack, 48,204 mean of 3 at C104; a suffix `r` = replicate); `B4/RB` = the
teammate's Triton run and its reference; `kdc1/kda1` = same-node DCP4 decode with / without the overlay's DCP kernels;
`A1` = the single scored AgentX run of a config (no A2 replicate).

## Tree position

- Parent handoff: `root` (PD-disaggregated AgentX throughput tuning knowledge tree, distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs (link by id, read their README for the full content):
  - `kf-decode-overlay` - Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE); it covers
    `topk-v2-gating` and `fused-indexer` inline.
  - `aiter-gemm-retune` - Retune untuned GEMM shapes harvested from the live log.
  - `sparse-mla-2gib` - Triton sparse MLA slow path when the KV pool tensor > 2 GiB.
- Sub-items covered inline here (section "Sub-items"): `dsa-backend-choice`, `moe-kernel-roofline`,
  `triton-config-pitfalls`, `kernel-profiling-graphs`, `kernel-ab-protocol`.
- Cross-links (edges from tree.final.json):
  - `kernels` itself: none.
  - `kf-decode-overlay`: `informed-by -> decode-step-anatomy`, `uses -> kernel-overlay-tool`,
    `verified-by -> live-config-verification`.
  - `sparse-mla-2gib`: `related -> prefill-step-anatomy`.
  - `triton-config-pitfalls`: `related -> correctness-gates`.
  - `kernel-ab-protocol`: `related -> matched-load-step-time`, `uses -> decode-bench-tools`.
  - Incoming: `decode-step-anatomy` `feeds -> kf-decode-overlay` and `measured-by -> kernel-profiling-graphs`;
    `prefill-step-anatomy` `related -> sparse-mla-2gib`, `related -> aiter-gemm-retune`;
    `draft-quantization` `triggers -> aiter-gemm-retune`; `dcp-step-levers` `related -> kernel-ab-protocol`;
    `model-intake` `related -> moe-kernel-roofline`; `decode-bench-tools` `serves -> kernel-ab-protocol`;
    `kernel-overlay-tool` `used-by -> kf-decode-overlay`; `case-llrepro-48k` `exercised -> kf-decode-overlay`.

## How to run

Decision guide: which item applies when, in what order, and what it did on GLM-5.2. Work top to bottom; each row is
one variable vs a stated reference (see `kernel-ab-protocol`). `items/command` holds the diagnostic commands of every
step (backend choices, step-p50 extraction, graph-replay check, GEMM fallback harvest, pool-size check).

| order | item (id) | apply when | what to do | GLM-5.2 effect | cost |
|---|---|---|---|---|---|
| 0 | `kernel-ab-protocol` (inline) | always, before any kernel change | decode-only mount, one variable, read TPOT + decode step p50 + score; fixed-batch decodebench with swapped GPU halves for small effects | run-to-run spread ~3 % (same node), ~+-0.9 % C80 cross-node replicates | hours |
| 1 | `kernel-profiling-graphs` (inline) | before choosing a kernel target | rank kernels in the deployment's graph mode; shapes from an eager twin at the same bs; verify graph replay by execution counts | gave the verify-step ranking (MoE gemm1 20.6 %, RCCL 13.4 %, sparse MLA 12.4 %, gemm2 10.0 %; single-kernel shares of the p1g2 graph-ON verify; grouped by op as in decode-step-anatomy: routed MoE 35.5 %, sparse-MLA path 18.4 %, RCCL 13.4 %, o_proj 10.0 %) | 1 day |
| 2 | `dsa-backend-choice` (inline) | sparse/MLA attention with several backends | check the vendor recipe per TP size + quantization; verify the names against the image's argparse; A/B triton vs tilelang on both legs | +5.94 % total tok/s/GPU, TTFT p50 -24.18 % (teammate P8D8 C80, second-hand); triton + index_share +12.5 % joint (same-node C40) | flag |
| 3 | `aiter-gemm-retune` (child) | GEMMs through a tuned-table dispatcher that logs fallbacks | harvest 'not found tuned config' shapes from the live log -> tune offline -> mount csv -> verify merge | csv #1 +0.9 % (llr29 47,014 -> llr32 47,447, C96), step p50 43.3 -> 42.1 ms; csv #2 neutral | ~1 h tuning |
| 4 | `moe-kernel-roofline` (inline) | MoE share of the step is large | byte-count the MoE op from the weight shapes; compare to measured streaming bandwidth before writing a MoE kernel | op bytes-bound at ~6.7 TB/s, <= 1.10x left | 1 day |
| 5 | `kf-decode-overlay` (child) | decode step-bound, a few ops dominate the verify step | model-specific kernels at the live verify row counts, delivered as a decode-only sitecustomize overlay, shape- and forward-mode-gated | +18.9 % (ppda1 34,288 -> ppda2 40,780, C80); +8.0 % (llr3 37,743 -> llr5 40,777, C80) | weeks (kernel team) |
| 6 | `sparse-mla-2gib` (child) | a Triton gather kernel on AMD reads a pool tensor > 2^31 bytes | microbench at the production pool size; if time steps at 2 GiB, fix by per-segment launches + LSE combine | microbench 3.71 -> 5.12 ms per call (+38 %, teammate microbench, raw logs read); fix not implemented, estimate 4-5 % of prefill compute (teammate estimate) | days |
| always | `triton-config-pitfalls` (inline) | any hand-tuned Triton config or new JIT kernel switch | per-M one-process-per-case sweep, GPU compile gate, known-answer correctness gate | LLVM abort at M=256 (fixed by config=None); per-M MLA bmm configs neutral (+0.9 %); JIT grouped-topk 0/48 garbled | - |

Suggested procedure for a new model (a default order, not a checklist; the table order and these steps are guidance,
adapt them to what the analysis shows and keep some budget for exploratory runs):

1. Analyse before spending GPU hours (see "Cheap analysis" in `## Open directions`): read the kernel's code path with
   LSP/serena, search upstream issues/PRs, read the existing logs/traces, and write down the hypotheses a run would
   discriminate. Run the experiment only if it can tell them apart; this matters most for the costly levers
   (overlay kernels, profiling campaigns, the 2 GiB fix).
2. Check that the leg is step-bound (GPU busy inside the forward; decode running count at the cap or KV-bound) with the
   bottleneck methods of the tree; if it is not, kernel work is unlikely to pay and the binding stage is elsewhere
   (`bottleneck-localization`).
3. Set up measurement (`kernel-ab-protocol`): a decode-only mount path (bind-mount files / data, no image rebuild), a
   step-p50 extractor from the scheduler log, and a replicate pair of the reference to know the noise band.
4. Attribute the step (`kernel-profiling-graphs`): time ranking in graph mode, shapes from an eager twin, verify-graph
   kernels actually present in the trace (count kernels per graph launch). Keep profiling off shared nodes and out of
   score runs: on GLM-5.2 both distorted the numbers (RCCL 45-70 %, a -6.6 % "score").
5. Take the cheap levers first: attention backend flag (row 2 of the table), GEMM fallback harvest and retune.
6. Bound each candidate from its share of the step before coding it: an op at < 2 % of the step cannot beat a ~3 %
   noise band; a bytes-bound op at its streaming ceiling has <= 1.1x left.
7. For the remaining hot ops, write kernels at the live shapes (`kf-decode-overlay`): verify rows = draft tokens x
   running requests per rank; validate on real dumped inputs for every forward mode that reaches the entry point
   (a correctness hazard: a verify-validated kernel faulted the GPU from another mode).
8. Before reading numbers, glance at engagement (per-rank decision log lines, merge lines, fallback lines): silent
   no-ops were common on GLM-5.2 and void a result.
9. Keep a change when decode step p50 falls and score/qps rise beyond the noise band; a real-acceptance correctness
   gate is still owed before calling the stack deliverable (owed on GLM-5.2 for the overlay).

The package's checks (summary.json status, README sections, no secrets) are a minimum bar; polishing trivia in
them is a waste of tokens. If several one-knob kernel changes in a row land inside the noise band, step back to the
structural options in `## Open directions` rather than grinding the next config.

## Result

Headline results of the children and the inline items on GLM-5.2 (MI355X; all throughput with simulated MTP
acceptance, so speed only). Score = AgentX total tok/s per GPU (tok/s/chip) unless the metric column says otherwise.

| item | run (label) | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| `kf-decode-overlay` | ppda2 = ppda1 + overlay | ppda1 34,288 | 40,780 | +18.9 % | C80 | 4+4 cross-node PP4xTP1 -> TP4/DP4 DPA, EAGLE 5/1/6 | 2026-10-23 | kept | experiment, single run |
| `kf-decode-overlay` | llr5 = llr3 + overlay | llr3 37,743 | 40,777 | +8.0 % | C80 | teammate 4+4 kit reproduced | 2026-10-24 | kept | experiment, single run |
| `kf-decode-overlay` (topk-v2-gating) | llr7 = llr6 + TOPK_V2=false | llr6 40,937 | 41,679 | +1.8 % | C80 | same | 2026-10-24 | kept | experiment |
| `kf-decode-overlay` (DCP) | kdc1 DCP sparse+indexer | kda1 27.06k | 25.6k | -5 % | C56 | same-node DCP4 decode | 2026-10-23..25 | rejected | experiment |
| `kf-decode-overlay` (fused-indexer) | llr42 fused indexer live | C104 mean 48,408 | 47,674 | -1.5 % | C104 | best stack | 2026-10-27 | rejected | experiment |
| `aiter-gemm-retune` | llr32 = llr29 + decode BF16 csv #1 (75 shapes) | llr29 47,014 | 47,447 | +0.9 % | C96 | 4+4, EAGLE 3/1/4 | 2026-10-26 | kept (inside noise) | experiment, single run |
| `aiter-gemm-retune` | llr35 = llr33 + csv #2 (49 FP8-draft shapes) | llr33 47,957 | 47,843 | -0.2 % | C96 | same | 2026-10-26 | neutral (kept, no fallbacks) | experiment |
| `sparse-mla-2gib` | prefill sparse MLA, pool 6.2 GB | pool 0.3 GB 3.710 ms | 5.119 ms per call | +38 % time | - | microbench, one GPU, seq 8192, 64 heads, top-k 2048 | 2026-10-27 | open | experiment (teammate's microbench; raw result files read) |
| `dsa-backend-choice` | B4 = RB + DSA triton on P and D | RB 21,481 (tilelang) | 22,756 | +5.94 % | C80 | teammate P8D8, 16 GPUs on two nodes | 2026-09-28 | kept | second-hand, single run |
| `dsa-backend-choice` | same-node triton + index_share | ~149,601 total tok/s (tilelang, idx=false) | 168,260 total tok/s | +12.5 % (joint) | C40 | same-node 1P1D P4D4, EAGLE 5/1/6 | 2026-09-23 | kept | experiment, joint with index_share; reference self-computed from a partial (89 %) window |
| `triton-config-pitfalls` | llr28 = llr24 + per-M MLA bmm configs | llr24 44,432 | 44,847 | +0.9 % | C96 | 4+4, EAGLE 5/1/6 | 2026-10-26 | neutral (not carried) | experiment |
| `triton-config-pitfalls` | JIT grouped-topk =1 on v0.5.21 | =0: 48/48 | 0/48 known-answer | - | - | teammate 3P1D | 2026-10-12 | fixed (=0) | second-hand (teammate experiment) |
| `kernel-profiling-graphs` | llr7r = llr7 + profiling | llr7 41,679 | 38,935 | -6.6 % | C80 | 4+4 kit | 2026-10-24 | void | experiment |

Noise band: C80 cross-node replicates on the kit about +-0.9 % (3 runs x 2 configs); same-node and node-to-node
spread about 3 %; the C96 stack had llr35 / llr35r = 47,843 / 47,950 (+0.2 %). Most rows above are single runs; only the
overlay rows exceed the band by a wide margin. Per-child detail (all runs, knobs, traps) is in each child's README and
`items/result/summary.json`.

## Environment

Placeholder form; full detail in `items/env/environment.md`.

- Hardware: AMD Instinct MI355X (gfx950, 288 GB HBM, 256 CUs), 8 per node. Serving shapes: 4+4 cross-node
  `<prefill-node> -> <decode-node>` (KV over Mooncake RDMA, 8 rails) and same-node 4+4 on one `<tuning-node>`.
- Software: `${IMAGE}` = SGLang ROCm image + local patches; generations used in this branch: v0.5.19
  (`0.5.19.dev20260917+ga9fb1c3238`), v0.5.21, v0.5.22 (`0.5.22.dev20261018+g8dee3f6bdb`) and the SGLang DCP overlay
  commit `93034eba91`; ROCm 7.2; Triton 3.7.0; aiter / hipBLASLt / FlyDSL as built into the image; rocprofiler-sdk
  1.1.0; InferenceX AgentX `918524ff`, trace set cc-traces-weka-062126.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): DSA sparse attention (index top-k 2048), MLA latent KV (FP8 576 B rows),
  MoE with 257 experts in the fused kernel (top-k 9, hidden 6144), EAGLE MTP 5/1/6 (K5) or 3/1/4 (K3).
- Workload: AgentX closed-loop agentic mix, 3600 s, simulated acceptance 3.61 (K5) / 2.99 (K3).

## Watch out

- **Simulated acceptance is not correctness.** Every throughput number here force-accepts drafts. The overlay, the
  GEMM csvs and the MLA bmm configs had no real-acceptance end-to-end run; the best stack that carries them garbles
  under real acceptance (main suspect elsewhere, see `best-stack-garble`). A kernel-opt env flag inherited from
  another image (JIT grouped-topk) garbled 0/48 on v0.5.21 (teammate gate, second-hand).
- **Engagement is not the flag you passed.** Silent no-ops seen on GLM-5.2: a default env routing top-k away from the
  overlay; a built-in fast path pre-empting small batches (rows <= 48); a hook target module renamed in the image;
  a kernel's own row cap; a DCP decode path that reaches none of the non-DCP kernels; graphs captured but never
  replayed in a bench tool. Check per-rank decision / merge / replay counts every run.
- **Forward mode matters, not only shape.** One entry point was reached by decode, target verify and draft extend; a
  kernel validated for verify faulted the GPU when reached from another mode.
- **Microbench != e2e.** Bound the gain from the op's share of the step (here an estimated ~0.9 ms of ~55 ms for MLA bmm, inference) and keep
  only if decode step p50 falls in the real run.
- **Profiling perturbs and lies.** A profiled run is not a score (-6.6 %); the verify graph was unprofilable with three
  tools; ROCm traces carry late end timestamps that fake stalls; a profile beside another job inflated RCCL to 45-70 %.
- **Backend availability is image-specific.** A recipe's backend names (flydsl, aiter top-k) were rejected by the
  pinned image's argparse; the aiter DSA prefill backend OOMs on long prompts; tilelang stalls ~11 s per new shape
  bucket on all DP ranks.
- **Hand-tuned Triton configs can crash the compiler** at one M (M=256); the logged batch (2174 tokens) was not the
  faulting call. CPU-interpreter tests passed a kernel that failed to compile on the GPU.
- Single runs dominate this branch; closed-loop mix drift (ISL mean +2.8-5.1 % with the overlay) moves the score.
  Read qps, TPOT, step p50 and ISL together.
- Not publishable as-is: an InferenceX-style publication allows the upstream image only, so the overlay, mounted
  csvs and engine patches must be upstreamed first (the overlay kernels would need re-implementation in aiter).
- Open: verify-graph kernel breakdown (no working method), bucketed prefill GEMM retune, sparse MLA per-segment fix,
  MoE EP4 vs TP4 under DCP, real-acceptance gate of the overlay. Full list: `items/watchout`.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated:** DSA triton vs tilelang on our own stack (only joint with index_share, or second-hand);
  a kernel breakdown of the verify graph (torch profiler 0 records, eager decode crashed at `topk.hip:184`, `rocprofv3
  --attach` wrote nothing) and of the draft-decode graph (0 kernels, cause unknown); bucketed prefill GEMM retune;
  sparse MLA per-segment fix (not implemented); MoE EP1 vs EP4 under DCP (not run); v0.5.21 vs v0.5.19 aiter MoE timing
  (~235 vs 188-199 us, comparison not run); which option of the absorb-bmm hand config aborts LLVM (waves_per_eu 4
  suspected); JIT grouped-topk perf (never isolated); tilelang JIT cache pre-warm; why the fused indexer and per-M MLA
  bmm configs did not move step p50; real-acceptance gate of the overlay.
- **When the conclusion could flip (inference):** the triton DSA choice is per heads-per-rank (cookbook: TP4 triton,
  TP8 tilelang) and its sign was concurrency-dependent (2P1D C80 -0.37 %, C256 +9.29 %, second-hand); the MoE "<= 1.10x
  left" was measured at bs10/bs12 only, so larger decode batches may leave compute headroom; per-M bmm configs touch
  only the FP8 absorb path (DPA), not DCP with KEEP_KV_B_BF16; the 2 GiB cliff needs a per-layer pool > 2^31 bytes on
  AMD Triton; the overlay engages only on a non-DCP EP1 decode with verify rows <= 128.
- **If this lever stalls:** go back to the binding stage (`decode-bound-diagnosis`, `decode-step-anatomy`) and to
  structural options: `decode-dpa-vs-dcp`, `dcp-step-levers`, `decode-max-running-graph-bs`, `mtp-depth`, P:D ratio
  `shape-pd-ratio-instances`, `deployment-shape`, decode prefix reuse `context-resend-decode-radix`, `async-cpu-tier`.
- **Cheap analysis before a GPU run on a new model:** read with LSP/serena `forward_mla_rocm.py` (`_absorb_bmm_config`,
  `rocm_absorb_q_bmm` -> aiter `batched_gemm_a8w8`), `_forward_aiter_extend` -> `aiter.mla.mla_decode_fwd` sizing,
  `tilelang_sparse_fwd` buckets, `decode_cuda_graph_runner.can_run_graph` (`can_run_decode_cuda_graph`) and the image's
  `--dsa-*-backend` argparse choices; search upstream for sglang #39517 (NEXTN memory fault in the ck_tile paged-KV
  prefill kernel on a non-DSA model; `--attention-backend triton` workaround; analogy only, not a DSA-backend result), #46829 (absorb-bmm LLVM
  abort), ATOM/Infera PR #209 (per-M bmm configs), commit 6657f7d8 (JIT grouped-topk) and the vendor cookbook. Read the
  graph-ON op share of the step, decode `Decode batch` step p50, aiter "not found tuned config" lines, graph execution
  counts and per-layer pool bytes. Skip the run when: the op is < 2 % of the step, the op is at its streaming ceiling,
  there are no fallback lines, the pool is <= 2 GiB, or the backend name is absent from argparse; the run is decisive
  when a large, engaged op has a bounded gain above the ~3 % noise band.

## Sub-items

### dsa-backend-choice - DSA attention backend (triton vs tilelang)

Transferability: [arch:DSA, MI355X]. Knobs: `--dsa-prefill-backend {triton|tilelang|aiter|...}`,
`--dsa-decode-backend ...`, `--dsa-topk-backend {sgl-kernel|torch|flashinfer}` (empty = sgl-kernel).

- Vendor recipe (official source, read 2026-09-19): AMD's GLM-5.2 cookbook states the MI355X MXFP4 gfx950 tp=4 recipe
  uses triton DSA backends (also SGLang's ROCm default; five-step MTP validated) and tp=8 recipes stay on tilelang.
  Our launcher had hard-coded tilelang. Not A/B'd in isolation by us. An upstream issue (#39517) reporter found
  `--attention-backend triton` +54 % where the aiter ck_tile paged-KV prefill kernel faulted under NEXTN, on a non-DSA
  model (Qwen3.5 hybrid; analogy only, not a DSA-backend result; second-hand, not reproduced here).
- Same-node 1P1D P4D4, C40, v0.5.19 image: triton + `index_share_for_mtp_iteration=true` 168,260 total tok/s vs
  ~149,601 for tilelang + idx=false (+12.5 %), joint change, single run (2026-09-23). The reference was self-computed
  from a run that died at 89 % of its window, so the split is approximate.
- Teammate P8D8 C80, 16 GPUs on two nodes (second-hand, 2026-09-28): only the P and D DSA backends switched
  tilelang -> triton:
  total tok/s/GPU 21,481 -> 22,756 (+5.94 %), output +3.38 %, completions +5.32 % (output length -1.85 %), TTFT mean
  -28.79 %, p50 -24.18 %, p90 -32.25 %, P queue mean 1,894.5 -> 985.27 ms, ITL mean -0.74 %. Matched pairs: P forward
  envelope -37.07 %, miss -0.36 %, D generation -1.39 %; D wait-for-KV 14.68 -> 9.55 s. The teammate reports a separate
  16-request real-acceptance known-answer gate of B4 passed (second-hand). The gain is on the prefill side (queue/service), not the
  decode; P and D were switched together and the envelope is not pure kernel time. Another teammate's 2P1D sweep
  showed a concurrency-dependent sign (C80 output -0.37 %, C256 +9.29 %), second-hand.
- Pitfalls: (1) (own code read in the image) the v0.5.19 image's argparse accepted no `flydsl` backend and no `aiter` top-k; a config requesting
  them killed the engine at start-up, so tilelang + sgl-kernel were substituted and the run was labelled with the
  substitution. Read the image's `--help` first. (2) tilelang sparse attention JIT-compiles two kernels per
  inner_iter bucket (up to 6 buckets on gfx950), ~11 s each (11.22 s, 11.06 s measured), while every DP rank waits;
  the cache inside the container is lost on restart (fix proposed: host-mounted cache per image id, pre-warm all
  buckets; not implemented; teammate measured < 1 % TTFT impact at C40; the whole item is second-hand, 2026-09-24).
  (3) `--dsa-prefill-backend aiter` (v0.5.22, aggregated TP4; teammate experiment, second-hand, 2026-10-23): GSM8K passed but all 128 long-context requests failed with a 64 GiB logits allocation
  (`_forward_aiter_extend` reuses `aiter.mla.mla_decode_fwd` sizing: tokens x splits x heads x dim), rejected.
- Lesson: the attention backend can be the largest single prefill-side lever; check the vendor recipe per heads-per-rank
  and quantization, validate names against the image, include long prompts in the gate, pre-warm JIT buckets.

### moe-kernel-roofline - MoE kernel share and roofline

Transferability: [arch:MoE, MI355X numbers].

- Share (decode-bench with synthetic KV, graph ON, TP4 / attn-DP4 / EP1, EAGLE 5/1/6, B=4 per rank, ISL 110,000,
  stock aiter MoE kernels, single profiled run, 2026-10-08): TARGET_VERIFY = 94.9 % of decode kernel time; inside verify, `gemm1_a4w4` (w13, gate+up) 6,818.8 us/iter
  = 20.6 %, `gemm2_a4w4` (w2) 3,320.0 = 10.0 %, MoE sort+quant 403.5 (1.2 %), grouped top-k 363.4 (1.1 %),
  shared-expert append 334.1 (1.0 %): about 34 % of verify in MoE kernels (sum computed for this handoff). gemm1 costs
  ~2x gemm2. Eager: gemm1 9,034.7, gemm2 5,817.3 us/iter.
- Roofline (kernel team report on its own best MoE solution, i.e. the overlay's MoE kernels, not the stock aiter ones;
  raw TCC counters; 2026-10-22, op at bs10/bs12): both GEMMs stream the weights at the measured achievable read
  bandwidth (gemm1 6.80-6.82 TB/s eager vs a 6.70-6.74 TB/s streaming ceiling; gemm2 fast mode ~100 % of its
  ceiling); compute at ~4 % of FP4 matrix peak; op 212-213 us vs a floor of ~194 us (minimum bytes 1,295.6 MB, w13 +
  w2 + scales, at 6.74 TB/s = 192 us, plus a ~2.3 us prologue launch floor) -> <= 1.09-1.10x left. Remaining levers: gemm1's shared-expert
  re-reads (47.7 / 58.8 MB), gemm2's placement-dependent slow mode, prologue latency.
- Open: v0.5.21 aiter MoE ~235 us/call vs v0.5.19 188-199 us in-model (possible FlyDSL kernel-choice regression;
  comparison not run). Under DCP4 decode the MoE runs EP4 and hits an untuned FlyDSL shape, whereas DPA4 and ATOM run
  TP4 / EP1 (code read 2026-10-23; EP1 under DCP not run).
- Lesson: compute the op's minimum bytes from the weight shapes (header-level byte accounting) and the measured
  streaming bandwidth before investing in a MoE kernel; at small decode batches nearly every expert is touched, so the
  op tends to be weight-streaming bound (inference; measured only for GLM-5.2 at bs10/bs12). Look at gemm1 and gemm2 separately, and check that the EP/TP layout's shapes are tuned.

### triton-config-pitfalls - Hand-tuned Triton configs and JIT kernel switches

Transferability: [specific Triton/ROCm], lessons agnostic. Related: `correctness-gates`.

- **Absorb-bmm config LLVM abort (v0.5.21, Triton 3.7.0, gfx950, 2026-10-09).** A prefill rank aborted in Triton
  `make_amdgcn` (`Sequence.h:275 iota_range`) from aiter `batched_gemm_a8w8` via `rocm_absorb_q_bmm`. v0.5.21 passes a
  hand-built `_absorb_bmm_config` for m <= 256 (`BLOCK_SIZE_M 64, BLOCK_SIZE_N 128, GROUP_SIZE_M 1, num_warps 4,
  num_stages 2, waves_per_eu 4, matrix_instr_nonkdim 16, cache_modifier .cg`). A one-process-per-case cold-cache
  sweep over M (H64 / K192 / N512; M = 2, 16, 64, 128, 256 and the logged 1351-2174) found only M=256 with that
  config fails (rc 134); the default config passes at
  every M. The logged batch (2174 tokens) was not the crashing call. Fix: mount `forward_mla_rocm` with the config
  returning None (v0.5.19 behaviour); filed upstream as issue #46829 (re-reproduced on sglang 8a455f1). Which option
  triggers it (waves_per_eu 4 suspected) is not isolated.
- **Per-M MLA bmm configs (Infera PR #209, ATOM recipe analysis, second-hand), 2026-10-26.** aiter's gfx950 bmm configs use BLOCK_M 64; any M not a
  multiple of 64 takes a masked path at 2-2.5x the time (claim of Infera PR #209, read but not reproduced by us). Regenerated per-M tables for our image (3 JSONs):
  microbench v-up verify M48-144 16.0-16.3 -> 5.0-13.3 us (x1.2-2.9), fused q-up verify x0.93-1.25 (slower at some
  M), estimated ~0.9 ms per step (inference). e2e llr28 44,847 vs llr24 44,432 (+0.9 %, inside +-0.9 %), decode step
  p50 55.3 -> 55.4 ms: neutral, not carried. Only applies to the FP8 absorb path (DPA), not to DCP with
  KEEP_KV_B_BF16 (bf16 torch.bmm).
- **CPU interpreter false pass (2026-10-21).** A radix-select merge kernel passed Triton CPU-interpreter unit tests but
  failed GPU compile on gfx950 (constexpr reassigned inside `tl.static_range`); fixed in overlay commit 93034eba91.
  Gate every new Triton kernel with a GPU compile + equality test before an A/B.
- **JIT grouped-topk switch.** `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` (upstream 6657f7d8, in the v0.5.19 nightly) was
  used in some v0.5.19-era runs (others had it off), never isolated; on v0.5.21 a teammate's 3P1D run with =1 failed the known-answer KV gate
  0/48 (first-token distribution abnormal), =0 passed 48/48 (2026-10-12). On ROCm v0.5.22 it only switches the MoE
  routing kernel, which is outside the top 12 of the decode profile (smallest shown 2.0 %), so its upper bound < 2 % is
  below the ~3 % run noise (code read + profile, teammate): evaluate such switches at kernel level, keep =0.
- Lesson: sweep the shape axis one process per case with a cold cache; diff a new version's kernel call arguments
  against the known-good version; file compiler/config bugs as issues; re-run a known-answer gate on every image change.

### kernel-profiling-graphs - Kernel attribution under CUDA/HIP graphs

Transferability: [agnostic, ROCm tools].

- Five rules (decode-bench README, 2026-10-08): (1) sort by `top_by_self_device_time_device_kernels_only`
  (`record_function` spans appear as device rows overlapping their kernels); (2) a profiled run is not a performance
  measurement; (3) attribute in the deployment's graph mode (graph ON gives kernels only; graph OFF gives CPU ops,
  grid/block and shapes) and join with an eager twin at the same bs for shapes; (4) DeviceTimer category names differ
  by graph mode (graph-OFF `decode` = the draft runner); (5) never profile while anything else uses the GPUs, and after a
  killed `docker exec` check the in-container process tree. Do not set `DEBUG_CLR_GRAPH_PACKET_CAPTURE`.
- 'Graph ON' that ran eager: a bench run exited 0 with graph execution counts target 0 / draft 0 / draft_extend 0
  because the tool set a renamed DP graph-eligibility flag (`can_run_dp_cuda_graph` instead of
  `can_run_decode_cuda_graph`); after the fix 30/30/30 replays. Verify replay by counts, not by the flag.
- Invisible phases: in graph-ON torch traces the draft-decode graph launch correlated to 0 kernels (cause unknown);
  in a DCP4 decode trace only 1 of 20 target-verify graph launches carried its 2,369 kernels, so the verify breakdown
  was one sample and the 13 % whole-trace busy figure an artifact. Count graph launches that carry kernels.
- Verify graph unprofilable on the 4+4 kit (2026-10-24/25): torch profiler 0 kernel records inside the verify graph
  (llr7r); `--disable-decode-cuda-graph` (llr18) crashed at start-up (eager draft_extend `topk.hip:184 lengths must
  have one entry per score row`, then a memory access fault); `rocprofv3 --attach` (rocprofiler-sdk 1.1.0, kernel +
  memcpy trace, 3 s) to decode DP0/DP2 (llr19) reported success and wrote nothing (its score 42,659 served as a
  replicate). Open.
- Perturbation: llr7r (llr7 + torch profile 40 decode / 20 prefill steps, py-spy, 1 s probes) scored 38,935 vs 41,679
  (-6.6 %). Prefill trace saves stalled the PP stages for ~45-49 s, and that window is estimated to account for ~82 %
  of the gap (inference, not isolated). ROCm traces carried late end timestamps (a 64 KB HtoD "200 ms"); clipping each op to the next op on the
  same stream reduced intra-step idle to 106 ms / 30 steps and withdrew earlier "6x top-k" / "8x small kernels"
  conclusions (teammate, 2026-10-27).
- Lesson: establish a working kernel-level profiling path for the graph-captured decode early; cross-check profiler
  totals against event-timer stage totals; keep profiled and scored runs separate.

### kernel-ab-protocol - How to A/B a kernel change

Transferability: [agnostic]. Related: `matched-load-step-time`; uses `decode-bench-tools`.

- Serving A/B: put the changed files in a decode-only mount tsv (`DECODE_MOUNTS_ADD`, `<src>\t<dst in container>`) or
  the kit's `DECODE_MOUNT_EXTRA` / `DECODE_ENV_EXTRA`, one variable vs the reference env, dryrun + token diff of the
  launch command, one scored run (A1) per config, and compare TPOT, decode step time from the decode log `Decode batch` lines and score at
  the same concurrency. Node-to-node / run-to-run spread ~3 %. A kernel change needs its own correctness check.
- Step time from the log: step ms = 1000 x running x accept / gen throughput per decode log line, binned by running
  count (busiest-rank binning in `matched-load-step-time`); compares like with like in a closed loop.
- Small effects: a fixed-batch engine-internal decodebench (cached prompts, waves of N, median step ms at running == N,
  two pairs with the GPU halves swapped). Short e2e smokes (300-600 s, 1 warm-up per lane) are not scores: a +12 %
  split (19,542 vs 17,409) vanished on swapped halves (16,914 vs 16,960); custom AR on/off smokes (17,102 vs 20,948)
  were noise and the decodebench showed AR on faster.
- Hygiene: an eager profile taken while another TP4 job ran on the other GPUs showed the DP-attention all-gather at
  62,159.6 us/iter (45.3 % of verify) vs 4,386.1 us (8.5 %) alone, and even a fixed-size sparse MLA kernel moved
  4,551.4 -> 7,142.8 us; profile alone. Detect silent graph fallback by counting eager collective (`NCCL INFO`) lines
  after the last graph capture (want 0).
- Decision: keep only if step p50 falls and score/qps exceed the noise band; < 3 % on a single run is unresolved.

## Mechanism (evidenced)

- Observed (run logs), not a proven mechanism: the kept decode kernel changes coincided with a lower step p50. On the
  kit, the overlay cut decode step p50 70.1 -> 55.3 ms and TPOT
  19.8 -> 16.5 ms (llr3 -> llr5); csv #1 cut it 43.3 -> 42.1 ms (llr32). Measured in the run logs.
- The DSA triton gain on the teammate P8D8 (second-hand) is prefill-side (P queue -47.99 %, P forward envelope -37.07 %, D generation
  -1.39 %), measured; which kernel is faster inside the envelope is not established.
- The sparse MLA 2 GiB cliff: measured step in time at the pool-size boundary; the cause (Triton AMD buffer loads only
  for operands <= 2^31 - 1 bytes) is a teammate's code read of Triton 3.7.0.
- The kernel team's MoE op is weight-streaming bound at bs10/bs12: counter-measured bytes and bandwidth (kernel team
  roofline report, read).
- Why the fused indexer and MLA bmm configs did not move the step is not established.

## Sources

- Child handoffs `kf-decode-overlay`, `aiter-gemm-retune`, `sparse-mla-2gib` (README + summary.json).
- Pack-up llrepro-k3-mtp (2026-10-26), README E2E table (llr24, llr28) and MLA bmm generator notes.
- Pack-up llrepro-atomdyn-tune (2026-10-25), README results (llr7, llr7r) and llr7r profile report.
- Pack-up llrepro-ppcomm (2026-10-25), README results (llr14, llr18, llr19).
- Pack-up decode-side-prefill-shapes (2026-10-08): kernel tables graph ON / OFF, decode-bench README "Profiling",
  working process R4/R5, graph-gate patch.
- Pack-up dcp4-pd (2026-10-22): notes section 14-15, results section 3, design note on indexer sharding section 9.
- Pack-up samenode-triton-idxshare C40 (2026-09-23) README; pack-ups samenode-p4d4 C40 and 1p1d-samerail C32/C40
  notes (backend substitution); DSA top-k / indexer bug analysis (cookbook backend note).
- Pack-up v0521-1p1d C44 (2026-10-12) working process R003; patch inventory (2026-10-27) S02 issue body.
- Decode-kernel handoff note (2026-10-23), measurement protocol.
- Kernel team MoE MXFP4 roofline report (2026-10-22); pending-work memo on the v0.5.19 vs v0.5.21 MoE timing.
- ATOM/Dynamo vs SGLang analysis (2026-10-23), sections 5.1-5.2.
- Teammate notes: router capacity campaign B4 result + comparison (2026-09-28), experiment summary analysis section 11,
  prefill JIT stall analysis (2026-09-24), prefill CAR notes on DSA prefill backends (2026-10-23), prefill-opt trace
  correction (2026-10-27), 3P1D v0.5.21 review (grouped-topk gate), aggregated TP4 profile notes.
- Optimization ledger (OPT_LEDGER, sections A and E) and the v0.5.21 debug poll ledger.
