# KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads)

## Purpose

A complete KernelForge (KF) campaign result for the sparse-MLA attention kernel of a **decode-context-parallel (DCP4)**
decode leg: GLM-5.2-MXFP4 on MI355X (gfx950), SGLang DCP branch (sglang 93034eba91, v0.5.22 base), decode TP4 EP4 DP1
`--dcp-size 4`. In this layout every rank holds all running requests, the 64 query heads are all-gathered over the DCP
group, and each rank attends only to the ~512 of the 2048 top-k slots it owns, returning an LSE so the caller can merge
the four partials. The function is `triton_sparse_mla_decode_splitk(..., return_lse=True, lengths=...)`, called from
`DeepseekSparseAttnBackend._forward_triton_dcp` once per layer (78) per TARGET_VERIFY with T = 6 x running requests rows.

The handoff covers the chain an engineer or agent repeats for a new model: why the non-DCP kernel work did not apply
-> task from metrics-derived synthetic shapes -> 11-iteration campaign (4 kept, 5 orchestration errors, 2 interrupted)
-> best 1.691x on the KF driver -> kernel A/B in the serving image + a sweep over every captured row count -> overlay hook ->
e2e A/B (bundled with the DCP indexer, then alone) -> what the result does and does not show.

Transferability: [arch:MLA] [arch:DSA] [arch:DCP] [arch:MTP] for the kernel content (any MLA decode whose attention is
split over owned KV slots with LSE merge, many short query rows, all heads on one program); [agnostic] for the method:
expected-gain arithmetic before the campaign, row-coverage sweep, isolated single-kernel e2e arms, and the traps.

Takeaway for a new model (all numbers are GLM-5.2 / MI355X / this DCP layout; re-derive them, do not carry them over): the kernel win was real and exact at the kernel level (iter5 1.45-1.91x at rows 144-576,
SNR unchanged, LSE error 0; KF best iter8 1.691x on its score), but it bought at most ~2 ms of a ~70 ms DCP verify
step (~2.8 %, inference), the same size as the ~3 % run/node spread. The isolated e2e arm (kdg1, sparse only) showed
TPOT 18.92 / 18.82 vs 19.44 / 19.26 ms, -2.3..-2.7 %, but on a different node than its base, so the gain is
**neither confirmed nor refuted**. Do the time-share arithmetic first: on a DCP decode the sparse MLA was ~4.9 % of a
traced verify step, so even an infinitely fast kernel caps the e2e gain near 5 %; the large shares were RCCL (25 %),
indexer logits (22 %), MoE GEMM (15 %) and top-k (13 %) (`pdx:dcp-step-levers`).

## How to run

The campaign recipe as it was done, with the step that was missing marked. Commands in `items/command`, task files in
`items/code/task/`, patches in `items/code/`.

0. **Analyze before spending GPU hours** (cheap, decisive):
   - *Which function does the live layout call?* Code read of the serving tree (serena/LSP: `dsa_backend.py`
     `_forward_triton_dcp`, `kernels/ops/attention/dsa/triton_sparse_mla_decode.py`). On GLM-5.2 the DPA kernel overlay
     was a measured no-op on DCP (kda1 vs kdb1: 27,062 / 27,051 vs 27,077 / 27,033 tok/s/chip, TPOT 19.44 / 19.26 vs
     19.38 / 19.26 ms) because DCP runs a different sparse kernel; that is what motivated this task.
   - *What can it buy?* `(prod_ms - target_ms) x calls per step / step ms`. Here: pristine P-weighted 0.0635 ms per call (the driver's `median_ms` = sum of P x case median over
     the 5 cases; the P weights sum to 0.902, so it is not normalized)
     x 78 = ~5.0 ms per verify step; KF 0.0385 ms -> ~1.96 ms saved of ~70 ms (~2.8 %). One DCP verify-step trace
     (bs 24 = 144 rows, legacy indexer) had sparse MLA 3.4 of 70.6 ms (4.9 %), i.e. 0.0436 ms per call, consistent
     with the driver's 0.045 ms at T144 (cross-check by inference). If the cap is near the e2e noise, plan replicated
     same-node arms up front or pick a larger share.
   - *Search upstream first*: `gh search prs --repo sgl-project/sglang "dcp sparse mla"` now returns sglang #44322
     (merged 2026-10-28, "Enable DCP on the triton sparse-MLA backend", returns the LSE from the triton kernel); diff
     its `triton_sparse_mla_decode.py` against the kernel you would optimize before building a task.
1. **Shapes from the live decode, not from the non-DCP workset.** DCP is DP1, so per-rank rows = 6 x all running
   requests. The task took the running-request histograms of two reference runs (ppdc1 C56 A1 + ppdc2 C72 A2, 50/50),
   snapped to the decode capture list: bs_graph 24 / 32 / 40 / 48 / 64 with P = 4.6 / 16 / 26 / 22 / 21 %; scored
   T192..T384 (86 % of the mass), T144 timed but unscored. The decode also captures bs 80 / 96 (rows 480 / 576) and
   runs draft-decode calls with 1..96 rows through the same function; these were not driver cases (covered later by
   the all-rows sweep).
2. **Build the task dir** (`items/code/task/`): the production file copied verbatim with a `dcp_sparse_mla_decode`
   entry equal to the backend's call, `.pristine.py` copy, `driver.py` (protected oracle), KF's `graph_harness.py`
   (identical to the sparse-MLA task's), `program.md`, `campaign.env` (`FELLOW=triton-fellow`, `SNR=30.0`, 11 target
   functions). Inputs are generated in the driver (seeded): KV shard fp8 [2,365,184, 1, 576] per pool, 8 pools per
   graph replay (working set above the 256 MB MALL), q fp8 [T,64,512] + [T,64,64], indices int32 [T,1,2048] with the
   owned slots (global slot % 4 == 0) packed first as local slots, then -1; `lengths` = owned count (~512); contexts
   lognormal (median 89k, sigma 0.90, i.e. p90 ~283k).
3. **Gate from the incumbent's measured precision plus the merge contract.** Pristine scores 35.58-35.65 dB vs fp32 over
   the owned slots, so the default 30 dB gate holds; because the caller merges ranks by LSE, the driver adds
   |LSE - ref| <= 0.05 (log2 units, ~3.5 % probability mass) per case (a failing case scores -100 dB) and requires an
   empty row to return LSE -2**30 (finite; `-inf` would poison the merge).
4. **Run the campaign** (`kernel-agents forge-loop`, one GPU, `--max-hours 8`, `--deadline-unix` for a lent node). It
   ran 10-23 13:00Z .. 10-24 ~05Z across three KF run segments (a watchdog kill and a node preemption in between) and
   stopped itself after 3 consecutive orchestration infrastructure errors with exit 0. Read the terminal reason in the
   log, not the exit code.
5. **Re-measure the candidate at every row count the decode captures** (draft 1..96, verify 144..576), not only the
   scored cases (done here in two steps: task-driver A/B in the serving image, all-rows sweep in the campaign image). This showed where the new code actually runs (rows >= 128 only, see Result).
6. **Integrate** through the decode-only overlay hook (`items/code/overlay_dcp_sparse_excerpt.py`; full mechanism in
   `handoff:kf-overlay-integration`), switch `INFERA_KERNEL_DCP_SPARSE=1`; dryrun token diff vs the base must be exactly
   mount + `PYTHONPATH` + switch.
7. **e2e: one kernel per arm, same node as the reference, replicated when the expected gain is near the spread.** The
   first round bundled DCP sparse + DCP indexer (kdc1) and was slower; it took two more rounds to attribute it.
8. **(Missing here) real-input replay** of the sparse call: the sibling DCP indexer was exact and 2.0-2.7x faster on
   synthetic inputs but slower in-model, which real captured inputs explained (`handoff:kf-campaign-dcp-indexer`).
   No such capture exists for this kernel.

Decision rule used: keep a kernel if the decode TPOT / score move beyond the noise band in a same-node A/B; a
kernel-level win alone is not a keep. By that rule this kernel is **open**, not kept (it is not in any best stack).

## Result

Summary: KF best iter8 1.691238x (0.0585 -> 0.0321 ms raw mean, SNR 35.58 dB); integrated iter5 1.639143x,
re-measured 1.45-1.73x per case in the serving image (weighted 0.0635 -> 0.0385 ms), x1.00 below 128 rows; e2e
sparse-only kdg1 TPOT 18.92 / 18.82 vs 19.44 / 19.26 ms on another node (open); bundled with the DCP indexer
(kdc1) -5.5 % score (rejected, caused by the indexer). Status: open. Numbers below are recorded experiments, not re-run.

### KF campaign (campaign `59707273`, triton-fellow, gate 30 dB + LSE <= 0.05, KernelForge f107746, 2026-10-23/24)

Driver case medians in ms (CUDA-graph replay over 8 KV shards; KF score = mean over the 4 scored cases of
pristine/candidate against pristine per-case medians; 3 measurements, KF keeps a conservative aggregate and
needs >= 1.005x over the current best (KF README; the exact aggregation was not re-derived here)). All rows in `items/result/iterations.csv`.

| iter | outcome | KF score | T144 (unscored) | T192 | T240 | T288 | T384 | change (KF plan / lesson) |
|---|---|---|---|---|---|---|---|---|
| pristine | baseline | 1.0 | 0.045506 | 0.053976 | 0.058481 | 0.074556 | 0.094126 | production split-K, H=16 head blocks |
| 1 | KEEP | 1.493033 | 0.032795 | 0.034215 | 0.035045 | 0.060451 | 0.062986 | one program per row over all 64 heads, 16x16 MFMA (`matrix_instr_nonkdim=16`), BLOCK_K 64, 3 stages, 4 warps |
| 4 | KEEP | 1.575815 | 0.031930 | 0.033070 | 0.034445 | 0.051381 | 0.061566 | rows beyond the 256 resident ones split into S tile pieces + reduce kernel (T288 60.5 -> 51.4 us); one [64,512] q load |
| 5 | KEEP, **integrated** | 1.639143 | 0.031275 | 0.032435 | 0.034015 | 0.047686 | 0.057096 | scalars as constexpr + empty-row select on the per-row 1/l scale |
| 8 | KEEP, **best, not integrated** | 1.691238 | 0.029475 | 0.031175 | 0.032130 | 0.047270 | 0.056950 | trip-count floor MIN_ITERS=3 folds pipeline guards (3638 -> 2670 instructions); LSE stored after outputs |
| 2, 7, 9, 10, 11 | orchestration error | - | | | | | | specialist infrastructure failed (4x) / 1800 s timeout (1x); stop after 9-11 |
| 3, 6 | no outcome | - | | | | | | interrupted (watchdog kill 10-23 15:48Z / node preemption; mapping to iterations is inference) |

SNR 35.58 dB at every kept iteration (= pristine); validation "Full suite: PASS SNR=35.6dB, ALL PASSED". Raw means
0.0585 -> 0.0321 ms (KF diagnostic). Per-iteration A/B detail recorded by KF (`lessons/iter_*.md`), as evidence of
what moved this kernel:

| tried | effect (KF-measured) |
|---|---|
| `matrix_instr_nonkdim=0` (compiler picks 32x32 MFMA) | 212 B scratch, 0.95x - 16x16 is mandatory |
| `num_warps=8` / `BLOCK_K=128` / `waves_per_eu=2` | 0.75x / 0.45-0.55x (scratch 724-1052 B) / always spills |
| async copy, `PIPE_STAGES` 2 or 4 | 1.13-1.27x vs 1.46x kept |
| `schedule_hint="memory-bound-attention"` | T240 34.5 -> 32.9 us but SNR ~15 dB, LSE error 0.6-1.1: miscompile, blocked |
| constexpr scalars alone / QK-scale fold / `tl.fma` PV | ~9 % / ~14 % / ~4 % slower; only constexpr + row-scale select won |
| `MIN_ITERS=2` / `.wt` or `.cs` output stores | guards only partly fold / ~1.5 % slower or mixed |
| diagnostics | per 64-slot tile ~2.6-2.7 us, unchanged with L2-resident KV -> bound by the in-workgroup MFMA/LDS/softmax chain, not memory (KF's reading); fixed cost per workgroup ~6-7 us; 414-447 registers per lane across iterations 1-8, 0 scratch, 1 workgroup per CU |

### Verification ladder (`items/result/kernel_ab.csv`)

| step | what | result | evidence |
|---|---|---|---|
| KF validation | driver suite, synthetic | SNR 35.58 dB, LSE ok, iter 1/4/5/8 | experiment (KF) |
| serving-image A/B | task driver, pristine vs iter5, CUDA graph, `${IMAGE}` | T144 0.045156 -> 0.031250, T192 0.054191 -> 0.032965, T240 0.059721 -> 0.034495, T288 0.075326 -> 0.048046, T384 0.096176 -> 0.056706 ms (1.45-1.73x); weighted 0.063548 -> 0.038455 ms; SNR 35.58-35.84 dB, LSE error 0.0000 | experiment |
| all-rows sweep | prod vs KF at every captured row count, campaign image | rows 1-96: x0.98-1.01 (the KF wide path is not taken); rows 144-576: x1.45-1.91; never slower beyond 2 % | experiment; candidate = iter5 (inferred from timing) |
| live CHECK | first eligible eager call (warm-up, dummy inputs) in kdc1 | sparse 100 dB vs original | experiment, weak (dummy inputs) |
| real-input replay | - | **not done** for this kernel | - |

Why rows <= 96 do not change (code read of the candidate): the wide path is behind a shape-only gate
`bs * (H // 64) >= num_cu // 2`, i.e. >= 128 rows on a 256-CU MI355X; smaller calls run the candidate's unchanged
split-K path. The overlay hook itself has no forward-mode gate, so its log said "-> KF" for every row count in kdc1,
including draft-decode calls of 1-96 rows (engagement log as reported in the session; the server logs are not in the
pack-up). Above 256 rows only 256 rows are resident at once (one ~447-register workgroup per CU), which is what the
iter4 overflow split addresses.

### e2e (`items/result/e2e.csv`; same-node P4D4, AgentX C56, 3600 s, simulated acceptance 3.61)

| round | node | decode KF kernels | score tok/s/chip A1 / A2 | TPOT mean ms A1 / A2 | TPOT p90 ms A1 / A2 | vs kda1 | status | evidence |
|---|---|---|---|---|---|---|---|---|
| kda1 | `<node-B>` | none (DCP base) | 27,062 / 27,051 | 19.44 / 19.26 | 21.58 / 21.47 | reference | - | experiment |
| kdb1 | `<node-A>` | DPA overlay (non-DCP kernels) | 27,077 / 27,033 | 19.38 / 19.26 | - | ~0 | neutral (no-op on DCP) | experiment |
| kdc1 | `<node-B>` | DCP sparse iter5 + DCP indexer iter4 | 25,578 / 25,683 | 21.33 / 21.13 | 26.68 / 26.76 | score -5.5 / -5.1 %, TPOT +9.7 % | rejected | experiment |
| kde1 | `<node-B>` | DCP indexer only | n/a (JSON not written) | 21.51 (A1, recomputed from per-request records) | 26.74 | TPOT +10.6 % | rejected (the indexer is the regression) | experiment |
| kdg1 | `<node-C>` | **DCP sparse only** | 27,306 / 27,400 | 18.92 / 18.82 | 21.04 / 20.96 | score +0.9 / +1.3 %, TPOT -2.7 / -2.3 % | **open**: other node, inside the ~3 % run/node spread | experiment, single run per bench |

Labels: kda1..kdg1 are the e2e round ids of this kernel round (k = kernel round); A1 = fresh bench, A2 = warm bench
on the same stack. Replicates: one stack per round, two benches each; no same-node replicate of kdg1 exists.
The kdg1 delta has the size the arithmetic predicts (inference: ~2.8 % of the step), which is why only a same-node,
replicated pair can decide it. Why kdc1 was slower is attributed to the DCP indexer (kde1 alone reproduces it); the
indexer's mechanism (selector cap overflow on real inputs) is in `handoff:kf-campaign-dcp-indexer`.

### Status

Open. Kernel: exact on synthetic inputs, 1.45-1.91x where it engages (>= 128 rows), unchanged below. e2e: not
separable from node spread in the one isolated arm; never part of a best stack. DCP kernel work was paused 10-25 (user decision); the later
best stacks used a DPA decode layout; iter8 was never integrated; no upstream PR was opened for this kernel.

## Environment

- Campaign: 1 x MI355X (gfx950) on a lent `<tuning-node>`, public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011`
  (ROCm 7.2, torch 2.9.1, triton 3.7.0) with KernelForge f107746 pip-installed; the kernel file is a standalone copy of
  the sglang 93034eba91 DCP kernel, so the image's sglang does not enter the measurement.
- Kernel A/B and e2e: `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches + sglang overlay 93034eba91 (DCP
  branch); one 8-GPU MI355X node per round, prefill GPU0-3 (PP4 x TP1, HiCache) -> decode GPU4-7 (TP4 EP4 DP1,
  `--dcp-size 4`, triton DSA, fp8 KV, EAGLE 5/1/6, graph bs 1..96), KV over Mooncake on the same node (the pack-up records HIP IPC; transport not
  re-verified here).
- Model GLM-5.2-MXFP4 (`${MODEL_DIR}`): 78 layers, DSA top-2048, MLA latent 512 + rope 64, sm_scale 0.0625.
- Full detail: `items/env/environment.md`.

## Watch out

- **No correctness claim e2e.** Every round used simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`). Kernel
  exactness rests on synthetic driver inputs (SNR = pristine, LSE error 0) and one warm-up CHECK on dummy inputs.
- **Engagement log != new code.** "-> KF" was logged for every row count, but rows < 128 run the unchanged split-K path
  inside the candidate; and the hook has no forward-mode gate, so draft-decode calls reach it too (correct by the
  all-rows sweep, not separately validated per mode). Read the candidate's own gates, not only the hook's.
- **Different-node comparison.** kdg1 (`<node-C>`) vs kda1 (`<node-B>`): the -2.5 % TPOT is inside the ~3 % run/node
  spread. Do not quote it as a gain.
- **Integrated != best.** The overlay was built from iter5 at 10-24 00:11Z while the campaign was still running; iter8
  (+3.2 % on the KF score, mostly T192/T240) arrived at 02:30Z and was never integrated or run e2e.
- **Synthetic slot sets.** Driver rows draw 2048 distinct random positions inside one contiguous context per request
  and own those with slot % 4 == 0, giving ~512 owned per row. Real page-table localization, owned-count spread and
  KV locality were never captured for this kernel; the sibling DCP indexer lost in-model for exactly this reason.
- **Bundled first round.** kdc1 combined two kernels and cost 5 %; attributing it needed two more node-rounds.
- **KF infrastructure.** Exit 0 after 3 orchestration infrastructure errors (iterations 9-11) looked like "finished" to
  the watcher; a watchdog race (heartbeat read between truncate and write) killed both DCP campaigns once; the overlay
  snapshot raced the campaign. See `items/watchout`.
- **KF's own measurement notes.** Driver per-iteration timings are noisy (T240 single samples 31.8-36.2 us); KF's
  in-process graph A/B (5 alternating rounds, ~1 min) matched the driver within ~1 % and was the better judge; fewer
  loop instructions did not predict speed.

## Open directions

- **Settle the e2e question cheaply**: same-node kda1-style vs kdg1-style arms, crossed over two nodes, with iter8
  instead of iter5. If the delta stays at ~2-3 % TPOT it matches the arithmetic and the kernel is worth keeping only
  as part of a stack; if it vanishes, the kernel-level speedup did not reach the step (then trace the step).
- **Real-input replay before any further KF time**: capture (q, localized indices, lengths) of the DCP sparse call
  from a live decode (graph off, as the indexer capture did), replay prod vs candidate per call (time, SNR, LSE). This
  is decisive for whether synthetic slot sets misrepresent owned counts or locality.
- **Coverage below 128 rows**: at C56 the 24 DCP indexer calls captured in an eager-decode run (kdf1; the sparse call
  sees the same TARGET_VERIFY rows by construction, inference) had 96-366 rows,
  10 of them 96-132 rows and 9 under 128; calls under 128 rows (and all draft-decode calls) get nothing. KF's gate `>= num_cu // 2` rows was never swept between 96
  and 144; a split-head or smaller-block variant for 64-127 rows is untested. Read the per-rank running-request
  histogram of the target deployment first; if most steps are under 128 rows this kernel cannot help.
- **Not tried inside the kernel** (KF plan items left open): fold the overflow reduce into the main kernel (~3 us),
  re-tune the split S for T384, in-kernel merge with an atomic counter.
- **Flip conditions for a new model**: more heads per DCP rank, fewer owned slots, or more rows per step change both
  the single-workgroup-per-row design (register-bound at ~447 per lane) and the share; a model with a larger
  attention share (dense attention, long top-k) makes this lever larger; a 304-CU or 80-CU part moves the 128-row gate.
- **Structural alternatives if the lever stalls**: the bigger DCP step shares (RCCL 25 %, indexer logits 22 %, MoE
  15 %, top-k 13 % in the traced step) and index-K sharding (`pdx:dcp-step-levers`, `pdx:decode-dpa-vs-dcp`); or a DPA
  decode layout, where the kernel team's KF bundle gave TPOT 14.7-15.3 -> 11.2-11.3 ms (`handoff:kf-campaign-sparse-mla`).
- **Upstream first**: sglang #44322 (merged 2026-10-28) brought DCP to the triton sparse-MLA backend upstream; compare
  its decode kernel with the 93034eba91 pristine before re-basing this patch, and search for later DCP sparse-MLA
  kernel PRs before opening a new campaign.

## Related

- `handoff:kf-campaign-dcp-indexer` (the sibling DCP kernel, its real-input replay and the kdc1/kde1 attribution),
  `handoff:kf-campaign-sparse-mla` (the DPA sparse-MLA campaign; same graph harness), `handoff:kf-overlay-integration`
  (overlay mechanism), `handoff:kf-campaign-fused-indexer` (another exact kernel win below e2e noise),
  `handoff:workset-glm52-decode`, `handoff:profile-e2e-live-server`, `handoff:kernel-profiling-overview`.
- `pdx:dcp-step-levers` (DCP verify-step kernel breakdown), `pdx:decode-dpa-vs-dcp`, `pdx:case-dcp-decode-leg`,
  `pdx:kf-decode-overlay`, `pdx:kernels`, `pdx:measurement-discipline`, `pdx:sim-acceptance-waiver`.

## Sources

- KF campaign artifacts (dcp_sparse): `forge_experiments/{campaign_config.json, best_result.json, forge_result.json,
  experience.jsonl, optimization_history.md, lessons/iter_00{1,4,5,8}.md}`, `best/iter_00{1,4,5,8}/{benchmark.json,
  publication.json, validation.txt}`, campaign git log (`751e3c3` .. `cabd158`); patches in `items/code/` regenerated with
  `git diff` and verified to map pristine -> iter5 and iter5 -> iter8 exactly.
- Task files `tasks/dcp_sparse/{program.md, campaign.env, driver.py, graph_harness.py}`.
- Pack-up kf-dcp-and-fused-indexer (2026-10-25): README, notes §1-§4, REPRODUCE, `results/summary.tsv`,
  `results/dcp_sparse_allrows.v0521img.txt`, the serving-image kernel A/B log (`dcpk.log`), round dryruns and audit,
  the all-rows sweep script; the overlay's `__init__.py` (DCP hooks) and `kf_dcp_sparse.py` (= iter5, md5 equal).
- Pack-up kf-decode-kernels-e2e (2026-10-23): kda1 vs kdb1 (DPA overlay on DCP) and the engagement read-out.
- Kernel catalog (Infera PR #221, open): `kernels/dcp_sparse/kernel.json` (versions, integration = kf-iter5-6af13db6).
- Session log of the kernel work (2026-10-23/24): engagement and CHECK read-out of kdc1, snapshot timing of iter5,
  expected-gain estimate, kdg1 node-spread verdict.
- PD-AgentX handoff dcp-step-levers (DCP verify-step trace, 2026-10-21); `gh pr view 44322 -R sgl-project/sglang`.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/dcp_sparse.kf-iter5-6af13db6.integrated.patch` (unreleased historical overlay, diff or raw log).
- `items/code/dcp_sparse.kf-iter5-to-iter8-cabd158e.delta.patch` (unreleased historical overlay, diff or raw log).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/overlay_dcp_sparse_excerpt.py.txt`](items/code/overlay_dcp_sparse_excerpt.py.txt)
- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
