# GLM-5.2 kernel overlay dispatch and qualification procedure

Successful overlay dispatch and validated operator installation procedure. The independent operator packages supply qualified gains.

This is the parent of the six GLM-5.2 KernelForge (KF) campaign handoffs. It also gives a side-by-side table of the six campaigns and compares the KF loop as it actually ran with agent_sys example 03 (`03_kernelforge_one_kernel`).

Applies to: a decode leg (or any serving phase) that is **step-bound** (GPU ~100 % busy inside the forward), where a few model-specific operators dominate the step and you have optimized replacements for them. It does not help when the phase waits on KV transfer, admission, or the router (`pdx:decode`, node decode-bound-diagnosis).

Transferability: **[agnostic]** for the integration pattern (import-hook overlay, gates, self-check, fallback, engagement audit, one-variable A/B, catalog record) and the KF-loop lessons; **[arch:DSA] [arch:MLA] [arch:MoE] [arch:MTP]** and gfx950-specific for the kernels and their gates.

Takeaway for a new model (the numbers are GLM-5.2 priors, simulated MTP acceptance, single runs unless stated): - The overlay was the **largest single decode lever** on GLM-5.2: **+18.9 %** on our PP4 prefill + DPA4 decode stack (ppda1 34,288 -> ppda2 40,780 tok/s/chip, TPOT 20.0 -> 14.2 ms) and **+8.0 %** on a reproduced teammate kit (llr3 37,743 -> llr5 40,777, decode step p50 70.1 -> 55.3 ms). A crossed same-node A/B (2 servers x A1/A2 = 4 benches per arm) gave TPOT mean 14.7-15.3 -> 11.2-11.3 ms (-24 %), p90 -32 %, score +1..+8 %. An ungated mode faulted the GPU.

## Source and conditions

Original recorded handoff: `kf-overlay-integration`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

The retained code, configuration and measured task output document the successful diagnostic/reproduction procedure.

## Procedure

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
| Decode uses a different parallel layout | Check exact active call path and select only the compatible validated operator | Verified engagement required |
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

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
