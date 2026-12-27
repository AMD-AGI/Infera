# Kernels and kernel configs

Only correctness-qualified positive effects and the controls needed to interpret them.

This is the overview handoff of the kernel branch of the PD-AgentX tuning tree: decode-kernel overlays, the sparse-attention backend choice, GEMM / bmm config tuning, attention micro-kernels, and the two methods that make any of that measurable (kernel attribution under CUDA/HIP graphs, and the A/B protocol for a kernel change). Its children hold the three big items; five smaller items are written inline below (section "Sub-items").

When it applies: after topology, router, memory and speculative-decoding settings are settled and one leg is step-bound, i.e. its GPU is busy inside the forward (for GLM-5.2 at C96: the decode leg, GPU ~100 % busy and KV usage ~0.90; in a separate decode-bench profile the EAGLE TARGET_VERIFY forward was 94.9 % of decode kernel time). Kernel work does not help a leg that waits on KV transfer, admission or the router. The exception is the attention-backend flag, which is a cheap launch-time choice and should be A/B'd early.

Transferability: **[specific tools, agnostic workflow]**. The kernels (a kernel team's generated decode kernels (KF) for GLM-5.2 MXFP4 shapes on gfx950), the aiter csv format, the Triton AMD 2 GiB rule and the DSA backend names are specific to GLM-5.2 / MI355X / ROCm SGLang. The workflow transfers to any model: rank kernels in the deployment's own graph mode, map the live batch-size distribution to kernel shapes, deliver kernels as decode-only runtime overlays or data files, verify engagement per shape and per forward mode, and keep a change only if the decode step p50 of a real run falls.

## Source and conditions

Original recorded handoff: `kernels`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience mla-absorbed-bmm-table-kernels-15](../../../../../../graph/routes/mla-absorbed-bmm-table.json). On SGLang v0.5.21 with Triton 3.7.0, setting the absorbed BMM config to None fixed the LLVM abort at M=256. Source locator: line:386 (kernels-15).

## Procedure

Decision guide: which item applies when, in what order, and what it did on GLM-5.2. Work top to bottom; each row is
one variable vs a stated reference (see `kernel-ab-protocol`). `items/command` holds the diagnostic commands of every
step (backend choices, step-p50 extraction, graph-replay check, GEMM fallback harvest, pool-size check).

| order | item (id) | apply when | what to do | GLM-5.2 effect | cost |
|---|---|---|---|---|---|
| 0 | `kernel-ab-protocol` (inline) | always, before any kernel change | decode-only mount, one variable, read TPOT + decode step p50 + score; fixed-batch decodebench with swapped GPU halves for small effects | run-to-run spread ~3 % (same node), ~+-0.9 % C80 cross-node replicates | hours |
| 1 | `kernel-profiling-graphs` (inline) | before choosing a kernel target | rank kernels in the deployment's graph mode; shapes from an eager twin at the same bs; verify graph replay by execution counts | gave the verify-step ranking (MoE gemm1 20.6 %, RCCL 13.4 %, sparse MLA 12.4 %, gemm2 10.0 %; single-kernel shares of the p1g2 graph-ON verify; grouped by op as in decode-step-anatomy: routed MoE 35.5 %, sparse-MLA path 18.4 %, RCCL 13.4 %, o_proj 10.0 %) | 1 day |
| 2 | `dsa-backend-choice` (inline) | sparse/MLA attention with several backends | check the vendor recipe per TP size + quantization; verify the names against the image's argparse; A/B triton vs tilelang on both legs | Check actual backend selection. Historical bundles did not isolate the effect. | flag |
| 4 | `moe-kernel-roofline` (inline) | MoE share of the step is large | byte-count the MoE op from the weight shapes; compare to measured streaming bandwidth before writing a MoE kernel | op bytes-bound at ~6.7 TB/s, <= 1.10x left | 1 day |
| 5 | `kf-decode-overlay` (child) | decode step-bound, a few ops dominate the verify step | model-specific kernels at the live verify row counts, delivered as a decode-only sitecustomize overlay, shape- and forward-mode-gated | Operator dispatch verified. The bundle lacks a qualified serving A/B. | weeks (kernel team) |
| 6 | `sparse-mla-2gib` (child) | a Triton gather kernel on AMD reads a pool tensor > 2^31 bytes | microbench at the production pool size; if time steps at 2 GiB, fix by per-segment launches + LSE combine | microbench 3.71 -> 5.12 ms per call (+38 %, teammate microbench, raw logs read); fix not implemented, estimate 4-5 % of prefill compute (teammate estimate) | days |
| always | `triton-config-pitfalls` (inline) | any hand-tuned Triton config or new JIT kernel switch | per-M one-process-per-case sweep, GPU compile gate, known-answer correctness gate | Check compilation and numerical gates for each selected shape, and measure the active backend | - |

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

## Applicability

Overview of the kernel branch for GLM-5.2-MXFP4 (DSA sparse attention, MLA latent KV in FP8, routed MoE, EAGLE MTP) served by SGLang v0.5.19, v0.5.21 and v0.5.22-based ROCm 7.2 images with Mooncake PD on MI355X (gfx950) and Triton 3.7.0, measured on AgentX with simulated acceptance. The admitted result is the absorbed-BMM Triton config fix: on SGLang v0.5.21 with Triton 3.7.0, config `None` compiles and runs at M=256 where the hand-tuned config aborted LLVM (rc 134, upstream issue #46829). Kernel work pays only when a leg is step-bound; the kernels, csv format, 2 GiB rule and backend names are specific to GLM-5.2, MI355X and ROCm SGLang, while the attribution and one-variable A/B workflow transfers.

## Watch out

1. Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) is not correctness: the decode overlay, GEMM csvs and MLA bmm configs never had a real-acceptance end-to-end run. Re-gate every kernel change and inherited kernel flag with a known-answer check on each image; `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`, inherited from another image, failed that gate on v0.5.21 (second-hand), so the command pins it to 0.
2. Engagement is not the flag you passed. Silent no-ops included a default env routing top-k away from the overlay (`SGLANG_OPT_USE_TOPK_V2`), a built-in fast path pre-empting small verify batches, a hook target module renamed in the image, a kernel's own row cap, a DCP decode reaching none of the non-DCP kernels and a bench whose captured graphs never replayed, so count per-rank decision, merge, fallback and graph-replay lines every run.
3. Gate kernels on forward mode as well as shape: one entry point is reached by decode, target verify and draft extend, and a kernel validated for verify faulted the GPU from another mode. Validate on real dumped inputs too, because a kernel that was faster on synthetic inputs lost end to end when real inputs overflowed its candidate cap.
4. Microbenchmark speedups did not carry to end-to-end runs here (per-M MLA bmm configs, a fused indexer). Bound the gain from the op's share of the graph-mode step first, and keep a change only if the decode step p50 of a real run falls and the score rises beyond the ~3 % band, reading qps, TPOT and mean ISL alongside because closed-loop mix drift also moves the score.
5. Profiling perturbs and can mislead: a profiled run is not a score, the verify CUDA graph could not be profiled (torch profiler recorded nothing, eager decode via `--disable-decode-cuda-graph` crashed at start-up, `rocprofv3 --attach` wrote nothing), and ROCm traces can carry late end timestamps that fake stalls, so clip each op to the next op on the same stream. Profile only in separate diagnostic runs on an otherwise idle node, since a profile beside another job inflated the RCCL share.
6. Backend names and behaviour are image-specific: check the `--dsa-*-backend` choices against the image's argparse (flydsl and aiter top-k were rejected by the v0.5.19 image and the engine died at start-up). The aiter DSA prefill backend ran out of memory on long prompts, and tilelang JIT stalls about 11 s per new shape bucket on all DP ranks and loses its cache on container restart.
7. Triton on gfx950: a hand-tuned config can abort the compiler at a single M (absorb-bmm at M=256, where the logged batch was not the faulting call) and CPU-interpreter tests passed a kernel that failed to compile on the GPU, so sweep one process per case with a cold cache and gate GPU compile and equality first. A gather kernel slowed once its pool tensor exceeded 2^31 bytes; microbenchmark at the production pool size (`pool_check`).
8. Overlays, mounted csvs and engine patches are not allowed in an upstream-image-only publication (InferenceX style); upstream them first, and expect the overlay kernels to need re-implementation in aiter.
