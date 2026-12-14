# KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows)

## Purpose

A complete KernelForge (KF) campaign result for one decode operator of GLM-5.2-MXFP4 on MI355X (gfx950): the
DSA sparse-MLA attention kernel that SGLang's Triton DSA backend runs once per layer (78 layers) in every
TARGET_VERIFY step of the decode leg (DP-attention layout, all 64 heads per rank, fp8 KV cache, top-2048 slots per
query row, MTP verify rows T = 6 x batch). It covers the whole chain an engineer or agent repeats for a new model:
workset -> KF task -> 14-iteration campaign -> best kernel (3.165x on the KF driver) -> independent re-measurement
(and why it first disagreed) -> kernel A/B inside the serving image -> overlay integration with gates and a live
check -> e2e A/B (as part of a three-kernel bundle) -> re-engineered upstream PR with its own single-kernel e2e.

Transferability: [arch:MLA] [arch:DSA] [arch:MTP] for the kernel content (any sparse/top-k MLA decode with all heads
on a rank and many short query rows); [agnostic] for the campaign method, the verification ladder and the traps.

Takeaway for a new model: the KF number (mean case ratio, CUDA-graph timing, workset shapes) was real and
re-measured in the serving image (3.13-3.48x), and a re-engineered version still gave -11.8 % median ITL on its own
in a DPA8 server. But the value only reached the deployment because (a) the timing mode matched production (graph
replay; eager timing showed 1.07-1.42x for the same kernel), (b) the gate was calibrated to the incumbent's measured
precision, (c) the overlay gated on forward mode and logged engagement, and (d) the kernel happened to engage at the
much smaller batches the deployment actually ran. The same kernel was a no-op on a DCP decode layout, which runs a
different sparse kernel (`handoff:kf-campaign-dcp-sparse`).

## How to run

The campaign recipe, in the order it was done (commands in `items/command`, task files in `items/code/task/`).

1. **Pick the target by time share, not step count.** The phase-2 decode workset ranked sparse MLA at 13.8 % of the
   distribution-weighted decode iteration (about 8.2 of 59.4 ms; 78 calls per TARGET_VERIFY plus 1 per DRAFT_EXTEND,
   so every microsecond saved counts x79 per iteration) (`handoff:workset-glm52-decode`).
2. **Build the task dir** (`items/code/task/`): the production kernel file copied verbatim from the image (public
   `triton_sparse_mla_fwd` signature kept, `.pristine.py` copy as oracle), `driver.py` (fp32 reference + graph timing,
   protected), KF's `graph_harness.py`, `program.md`, `data/` (8 workset safetensors, bs 8/10/12/14 x 2 contexts,
   md5-checked), `campaign.env` (`KERNEL_FILE`, `FELLOW=triton-fellow`, `SNR=25.0`, `TARGET_FUNCTIONS`).
   - Shapes per rank: `q_nope` fp8 [T,64,512], `q_rope` fp8 [T,64,64], KV pool fp8 [2,226,368,1,576], `indices` int32
     [T,1,2048], sm_scale 0.0625, d_v 512. Cases T = 6 x bs_graph, bs_graph 8/10/12/14 with P = 2/42/49/7 %;
     **scored T60_bs10 + T72_bs12 (91 % of the mass)**, T48_bs8 and T84_bs14 timed + gated but unscored.
   - Timing: one CUDA-graph replay runs the kernel over 8 distinct KV pools so the working set exceeds the 256 MB
     MALL (as 78 layers do); case_ms = step / 8.
   - Anchor the pristine baseline against the in-model profile before launching: driver 0.0898 / 0.1162 ms per call
     (bs10 / bs12) vs in-model ~89 / 114 us -> matched.
   - Write in `program.md` what the code does today: at T = 48/60 the launch has 192/240 CTAs (< 256 CUs) and takes the
     split-K path; at T = 72/84 it has 288/336 CTAs and takes the `kv_splits=1` path; the 2048 gathered KV rows per
     query row (1.18 MB) are shared by all 64 heads.
3. **Calibrate the gate from the incumbent.** The pristine split-K path scores only 26.5-27 dB vs fp32 at bs8/bs10
   (36.5 dB at bs12/14), so KF's default 30 dB would reject production itself. Gate = 25 dB, "improving precision is
   welcome".
4. **Launch** one campaign per GPU (`kernel-agents forge-loop ... --fellow triton-fellow --snr-threshold 25
   --gpu-target gfx950 --target-functions ...`), state on shared storage, `--resume` after preemption.
5. **Re-measure outside KF** before believing the number: fresh random indices + eager timing
   (`items/code/verify/independent_check.py`), and if it disagrees, the 2x2 {workset, random indices} x {graph, eager}
   (`items/code/verify/diff_check.py`; copy both next to `driver.py`).
6. **Kernel A/B inside the serving image** (in one process, overlay `FORCE_ORIG` toggle, graph replay, same cases).
7. **Integrate** with the overlay (`items/code/overlay_sparse_excerpt.py`): switch `INFERA_KERNEL_SPARSE=1`, gates
   TARGET_VERIFY + 64 heads + d_v 512 + no `topk_length` + rows <= 512, fallback on exception, one CHECK (KF vs
   original) on the first eligible eager call, which in a server is SGLang's pre-capture warm-up (not real traffic). Port the candidate to the serving tree's imports (v0.5.22 moved
   `q8kv8_topk_length_from_indices` to `sglang.kernels.ops.attention.metadata`).
8. **e2e A/B, one variable** (overlay mount + switches on the decode leg only; dryrun token diff = exactly that),
   crossed over two nodes. Read TPOT mean/p90 and the score, then the engagement log (`-> KF` per row count) and the
   served per-rank batch histogram.
9. **Decision rule**: keep if TPOT drops beyond the node spread (~3 %) on both nodes, kernel SNR stays above the
   incumbent-calibrated gate, and engagement is confirmed at the shapes the deployment serves. A comparison on real
   served inputs needs captured inputs (as the DCP campaigns did, `handoff:kf-campaign-dcp-indexer`); the warm-up
   CHECK does not provide it (see the verification ladder).

Cheap analysis before the GPU campaign (what decided this one):
- Read the dispatch in the production kernel (`_kv_splits_heuristic`, `_gfx950_sparse_mla_kv_splits`, BLOCK_H and the
  CTA count per T) against the CU count: the "several rounds of CUs at BLOCK_H=16, KV re-read once per head block"
  structure is visible from the code and the shapes alone, and it is what the winning iterations removed.
- Read the forward-mode routing in the attention backend (`DeepseekSparseAttnBackend.forward_{extend,decode}`) and the
  layout path for each parallelism mode (DPA calls `triton_sparse_mla_fwd`; DCP calls `triton_sparse_mla_decode_splitk`).
- Search upstream before porting: `gh pr list -R sgl-project/sglang --search "sparse mla gfx950"`; here #44322 (DCP LSE,
  merged into main after the KF base) changed the same file and produced the merge trap below.

## Result

Summary: KF best 3.165172x (iter 14, 0.1151 -> 0.0325 ms, SNR 31.75 dB, gate 25); re-measured 3.13-3.48x in the
serving image under graph replay (eager: 1.07-1.42x); e2e TPOT mean -24 % / p90 -32 % as part of a three-kernel
bundle (DPA, C56, simulated acceptance, crossed over two nodes, 4 benches per arm); single-kernel upstream form -11.8 %
median ITL (sglang PR #47278, open); no-op on a DCP decode layout. Numbers below are copied from the sources; tables
in `items/result/*.csv`.

### KF campaign (campaign `ae5da4c0`, triton-fellow, gate 25 dB, KernelForge f107746, 2026-10-20/21)

KF score = mean over scored cases of (pristine case ms / candidate case ms), minimum of repeated runs; aggregate wall
times do not reproduce it. Only kept iterations are listed (`items/result/iterations.csv`).

| iter | KF score | what changed (KF plan / experience lesson) |
|---|---|---|
| 2 | 1.105146 | wider head block + shallower pipeline for oversubscribed decode launches (BLOCK_H=32, PIPE_STAGES=2: 1.21x at bs12/14) |
| 5 | 2.022302 | route decode to split-K at BLOCK_H = H = 64 with computed splits (each CTA reads a row's 2048 KV rows once instead of 4x), async copy, wide reduce; SNR 37.4 dB |
| 7 | 2.104057 | value group widened to 256 with a two-stage pipeline + blocked reduce ("halves KV loads per row") |
| 9 | 2.165519 | accumulator rescale folded into the MFMA C operand, fp8 scale hoisted ("4 % free") |
| 10 | 2.227476 | `.cs` streaming hint on the KV gather (+2.9 %; "latency-bound, not BW-bound"), fp8 split-K partials |
| 12 | 2.837185 | P@V dots fenced out of Triton's chain layout to stop duplicated Q@K^T work |
| 13 | 3.107004 | head-interleaved [d/4][h][d%4] partial stores + own reduce (bs10 34.0 -> 30.6 us, bs12 38.9 -> 35.8 us) |
| **14** | **3.165172** | write-through partial/output stores + compile-time tile trip count (~3 %; "last-arriver combine loses"); commit 64fbeaa2, SNR 31.75 dB |

Best (iter 14), KF driver, CUDA graph, 8 KV pools: KF wall-time diagnostic (baseline_wall_ms -> best_wall_ms) 0.1151 -> 0.0325 ms (not the driver's P-weighted median_ms and not the score basis); T60_bs10 0.089891 -> 0.030615 ms,
T72_bs12 0.115826 -> 0.034125 ms; validation "Full suite: PASS SNR=31.8dB". Patch (pristine -> iter 14, 742 added /
103 removed lines, one file): `items/code/sparse_mla.kf-iter14-64fbeaa2.forge.patch`. Evidence: experiment (KF record, imported
into the kernel catalog, not re-run there).

### Verification ladder (`items/result/verification.csv`)

| check | where | result | evidence |
|---|---|---|---|
| independent, iter 5, fresh random indices, **eager** CUDA events, seed 777 | spare GPU, campaign image | 1.35x / 1.35x / 1.74x / 1.74x (bs8/10/12/14) vs KF 2.02x; SNR vs fp32 37.4-37.8 dB (pristine 25.3-36.6) | experiment |
| 2x2 on iter 14: {workset, random} x {graph, eager} | campaign image | graph 3.13-3.59x; eager 1.07-1.42x; index data changes < 3 %; candidate flat ~0.085 ms in eager | experiment |
| kernel A/B in the serving image (v0.5.22-based), graph, FORCE_ORIG toggle | serving image | T48 3.478x, T60 3.232x, T72 3.380x, T84 3.130x; SNR KF/fp32 31.8-32.2 dB, prod/fp32 26.5-36.6 dB | experiment |
| CHECK in the kernel A/B process (first eager call, workset inputs) | serving image | rows=48: SNR(KF vs orig) 25.69 dB, maxabs 0.3003 | experiment |
| CHECK in the e2e decode server (first eligible eager call = pre-capture warm-up) | e2e decode (KF arm) | rows=144 on each of 4 ranks: 100.00 dB, maxabs 0 (outputs identical; the warm-up inputs were not inspected) | experiment |

The eager/graph gap is the whole discrepancy: production decode replays CUDA graphs, so the graph number applies.
What the candidate does on the host per call in eager mode (~0.085 ms flat) was not established. The in-server
CHECK gave no precision evidence on served traffic: it fired once per rank on the warm-up batch and the two outputs
were bit-identical; no comparison on real requests was run for this kernel.

### e2e (`items/result/e2e.csv`)

DPA decode with the KF bundle (sparse MLA + indexer + MoE, overlay switches on the decode leg), same-node P4D4
(prefill 4 GPUs, decode 4 GPUs), SGLang v0.5.22-based tree, AgentX C56, 3600 s, **simulated acceptance 3.61 (speed
only, no correctness claim)**, crossed over two nodes:

| arm | runs (node A / node B) | score tok/s/chip | TPOT mean ms | TPOT p90 ms | TTFT p50 s |
|---|---|---|---|---|---|
| KF off (kfa1, kfa2) | A1/A2 on A, A1/A2 on B | 24,190 / 25,336 / 24,267 / 24,991 | 15.31 / 14.69 / 15.10 / 15.05 | 19.45 / 18.79 / 19.02 / 18.91 | 7.19 / 6.85 / 7.63 / 6.99 |
| KF on (kfb1, kfb2) | A1/A2 on B, A1/A2 on A | 25,529 / 25,763 / 25,850 / 26,180 | 11.29 / 11.19 / 11.33 / 11.34 | 12.84 / 12.82 / 12.95 / 13.02 | 8.65 / 8.37 / 8.53 / 8.20 |

TPOT mean -24 %, p90 -32 %, same on both nodes; score +1..+8 %; TTFT p50 +1.0..1.8 s with KF (cause not
established). **This is a three-kernel bundle: no sparse-only attribution in this stack** (kernel-level speedups in
the same image: sparse 3.13-3.48x, indexer 2.77-3.65x, MoE 1.09-1.13x).

Where it engaged: sparse MLA ran KF on every TARGET_VERIFY row count seen (6..144). The served per-rank decode batch
was mean 5.38 (KF off) / 4.60 (KF on), bs <= 8 in 88.3 % / 92.9 % of samples, while the campaign tuned bs 8-14. So most
of the served sparse calls had shapes (rows 6-48) that the campaign never scored (T48 was timed unscored: 3.478x in
the serving image; rows < 48 were not measured at kernel level). Inference, not measured: the upstream form of the
decode plan applies whenever at least 2 KV splits fit (rows <= num_CU / 2 = 128), which covers these small row
counts. Per-kernel in-model time after KF was never profiled.

Single-kernel e2e (second form, re-engineered for upstream, sglang PR #47278, OPEN as of 2026-10-29): GLM-5.2-MXFP4,
TP8 DP8 with DP attention, EAGLE 5/1/6, simulated acceptance 3.61, random 32k in / 1k out, concurrency 64, arms
alternating on one node: median ITL main 9.97-10.00 ms (3 servers) vs PR 8.80-8.84 ms (4-5 servers), -11.8 %; mean
TPOT 32.7-33.0 vs 30.9-31.7 ms. gsm8k (400 q, real acceptance, 3 servers per arm): main 0.942 vs PR 0.941 (weak
evidence for DSA: short contexts select every token). PR kernel table: 48 rows 90.2 -> 28.6 us (3.15x), 60 rows
2.83x, 72 rows 3.05x, 84 rows 2.92x, 96 rows 2.38x; 144/288/512 rows and 16-head / bf16 shapes unchanged
(main's path). PR SNR 37-38 dB vs main 25.8-36.5 dB at 48-96 rows.

### Other layouts

- DCP4 decode (TP4 EP4 DP1, `--dcp-size 4`): the DPA overlay was a no-op (no `triton_sparse_mla_fwd` decode call;
  the DCP path is `_forward_triton_dcp` -> `triton_sparse_mla_decode_splitk` with LSE, ~512 owned slots, ~200-290 rows):
  KF off 27,062 / 27,051 tok/s/chip, TPOT 19.44 / 19.26 ms vs KF on 27,077 / 27,033, 19.38 / 19.26 ms. A separate
  campaign followed (best 1.691238x, integrated iter5 1.639143x; sparse-only e2e TPOT 18.92 / 18.82 vs 19.44 / 19.26 ms
  on a different node, inside the ~3 % node spread) -> `handoff:kf-campaign-dcp-sparse`.

### Status

Kept (the bundle stayed on in the later DPA stacks of the PD work; never with an isolated paired sparse-only
baseline there). Integrated bytes = an import-adapted copy of iter 14 (not byte-identical to the KF commit). Upstream
form = PR #47278 (bf16 partials; differs from both).

## Environment

- Hardware: AMD Instinct MI355X (gfx950), 256 CUs, 256 MB MALL, ~8 TB/s HBM; one GPU per campaign (sparse MLA
  reference peak ~41 GB from the fp32 torch reference); e2e on one 8-GPU node per arm (prefill GPU0-3, decode GPU4-7).
- Campaign image: public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (torch 2.9.1+rocm7.2, triton 3.7.0,
  sglang 11bfd868, aiter e7d2453), chosen as the closest image to the measurement image (torch/triton identical,
  sglang/aiter descendants; the sparse MLA file differed by 269 lines, so KF re-baselined it).
- KF: KernelForge f107746 pip-installed into the image venv; agent model passed explicitly with `--model`.
- Serving image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang tree 93034eba91).
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`; MTP EAGLE 5/1/6; KV cache fp8_e4m3; DSA decode backend triton.
- Details: `items/env/environment.md`.

## Watch out

1. **Timing mode decides the speedup.** Graph replay 3.1-3.6x vs eager 1.07-1.42x for the same iter-14 kernel; the
   first independent check (eager) looked like KF over-claimed. Re-measure in the mode production uses and state it.
2. **Gate below the default can be right.** The incumbent itself fails 30 dB at bs8/10; a gate above it blocks every
   candidate. But a low gate admits precision loss: KF's fp8 split-K partials cost ~5 dB (31.5 vs 36.5 dB at 72-96
   rows); the upstream port switched to bf16 partials (37-38 dB, ~8 % slower than KF, still 2.4-3.2x vs main).
3. **Integrated != campaign best != upstream.** e2e numbers belong to the integrated adapted bytes; KF's 3.165x
   belongs to commit 64fbeaa2 in the campaign image; the PR is a third version. Pin the hash in every record.
4. **Forward-mode gate.** The kernel entry point does not see the forward mode; the overlay records it in the backend
   one level up and allows KF only on TARGET_VERIFY (the sister indexer patch faulted the GPU when called outside it).
5. **Shape drift.** Served per-rank bs 4.6-5.4 vs tuned 8-14. Check the served histogram before choosing cases.
6. **Layout changes the kernel.** DPA overlay on DCP decode was a no-op although the switch was on and runs completed;
   confirm engagement from the `-> KF` decision log, not the switch.
7. **Merging into a moved upstream.** A 3-way merge put main's `STORE_LSE` epilogue into KF's new reduce kernel (the
   wrong function); diff each kernel function body after a merge. `FIXED_TRIP` is incompatible with per-row
   `topk_length` (static assert added). KF's "no async copy" scope made bf16 caches 1.67x slower -> limited to fp8.
8. **KF records are not always clean.** The iter-12 lesson in `experience.jsonl` was replaced by a safety-classifier
   message; the version note in the catalog carries the real plan. The iter-14 record also shows KF refusing a write
   to the protected measurement files (the protection worked).
9. **Correctness**: simulated acceptance hides model-quality regressions; evidence is kernel-level SNR (workset and
   random indices) + the PR's gsm8k (weak for DSA). The in-server CHECK compared warm-up outputs only (identical).
   No real-acceptance run with the KF bundle on was done.
10. **A warm-up CHECK is not a live check.** The overlay's CHECK runs on the first eligible eager call; in a server
   that is the pre-capture warm-up batch, so it says the patched path runs, not that it is accurate on traffic. For a
   real-input comparison, capture inputs from the running server and replay them (the DCP campaigns did this).
11. TTFT p50 rose 1.0-1.8 s with the bundle on; cause not established.

## Open directions

- **No real-input precision check in the server**: capture `q_nope/q_rope/indices` + the touched KV rows from a
  running decode (TARGET_VERIFY, several row counts) and replay KF vs original offline.
- **Not isolated**: sparse-only e2e in the PD stack (only the bundle was A/B'd there); per-kernel in-model time after
  KF (no post-KF decode profile). A graph-mode kernel trace of the live decode (`handoff:profile-e2e-live-server`)
  would split the 24 % TPOT drop among the three kernels.
- **Small rows were never scored**: 88-93 % of served samples were bs <= 8 (rows 6-48). A follow-up campaign whose
  scored cases follow the served histogram (rows 6-48, plus the K3 = 4-row MTP shape) could find a different optimum;
  the PR table shows 96 rows already drops to 2.38x and > 128 rows falls back to main's path.
- **Precision/speed trade**: fp8 partials (+~8 % speed, -5 dB) vs bf16. Decide with a real-acceptance accept-length +
  long-context accuracy run, not gsm8k.
- **Flip conditions on a new model**: fewer heads per rank (TP attention instead of DPA), bf16 KV cache, a smaller
  top-k, or a different CU count change the CTA-rounds arithmetic that made BLOCK_H = H + computed splits win; redo the
  CTA count per T vs CUs from the code before launching. With DCP or other KV sharding the hot kernel is a different
  function entirely.
- **Structural alternatives if this stalls**: a fused gather + attention in another backend (aiter/ASM MLA decode,
  FlyDSL, HIP) when the drop-back constraint ("stay in Triton, same file") is relaxed; sharing gathered KV across the 6
  MTP rows of a request (indexer-side analogues: sglang PRs #47276 and #45307, both open as of 2026-11-02).
- **Cheap analysis first**: read `_kv_splits_heuristic` / `_decode_splitk_splits` with the served T range; search
  `gh pr list -R sgl-project/sglang --search "triton_sparse_mla"` and ROCm/aiter MLA decode PRs for an existing plan;
  read the engagement log of a short eager run before any e2e.

## Related

- `handoff:workset-glm52-decode` (the workset this campaign consumed), `handoff:kf-overlay-integration` (overlay in
  full), `handoff:kf-campaign-indexer`, `handoff:kf-campaign-moe-mxfp4`, `handoff:kf-campaign-fused-indexer`,
  `handoff:kf-campaign-dcp-sparse`, `handoff:kf-campaign-dcp-indexer`, `handoff:profile-e2e-live-server`,
  `handoff:kernel-profiling-overview`.
- `pdx:kf-decode-overlay`, `pdx:kernels`, `pdx:decode-dpa-vs-dcp`, `pdx:sparse-mla-2gib`, `pdx:sim-acceptance-waiver`,
  `pdx:decode-step-anatomy`.

## Sources

- Kernel catalog (Infera PR #221, open): `kernels/sparse_mla/kernel.json` (versions + notes), run record
  `kf-sparse_mla-iter014`, EVIDENCE.md.
- Campaign artifacts: `forge_experiments/{campaign_config.json, best_result.json, experience.jsonl}`,
  `best/iter_014/{publication.json, validation.txt, forge.patch}`.
- Task files `tasks/sparse_mla/{program.md, campaign.env, driver.py}`; candidate checks
  `sparse_mla.iter5.independent_check.seed777.txt`, `sparse_mla.iter14.diff_check.txt`.
- Pack-up kf-decode-kernels-e2e (2026-10-23): README, notes §1/§7-§10, results `summary.tsv`, `kbench` log,
  `kf_engagement`, `decode_bs_distribution`. Pack-up kf-dcp-and-fused-indexer (2026-10-25): `summary.tsv`.
- KF campaign notes (2026-10-21/23), upstream PR notes + PR body for sglang #47278 (2026-10-29); `gh pr view 47278`.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/sparse_mla.kf-iter14-64fbeaa2.forge.patch` (unreleased historical overlay, diff or raw log).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
- [`items/code/verify/independent_check.py.txt`](items/code/verify/independent_check.py.txt)
