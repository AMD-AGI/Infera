# kf_kernel_optimization — one operator through Hyperloom Kernel Forge, back into the serving engine, and an honest end-to-end verdict

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Kernel optimization starts through the primary `agent-sys-kernel-forge` skill.
This parent task owns serving-specific inputs and acceptance; embedded records are historical.

Choose one hot operator of a model's serving step and compose the primary Forge
skill with production validation, a gated serving overlay and a one-variable
end-to-end comparison. Write one `kernel_campaign_result` with an honest verdict:
`kept`, `neutral`, `rejected`, `void` (never engaged) or `open`. The skill owns
the shared kernel campaign procedure and executable helpers; this task supplies
its production contract and judges the serving outcome.

Historical examples below record the previous Forge revision, not a new Hyperloom run.
The method is the one the GLM-5.2 work paid for (six KF campaigns on MI355X / gfx950, `handoff:kf-overlay-integration`).
Its main lesson: **the KF speedup did not decide the end-to-end value.** The recorded sparse MLA, indexer and MoE operator gains require engagement and matched serving qualification before a bundle can be promoted.
What decided it was the operator's **time share** in the live step, whether the live **shapes, forward modes and
parallel layout** reached the patched function, **engagement proof** per served shape, and validation on **real
inputs**. All GLM-5.2 numbers below are priors from one model, image and GPU, not rules: recompute each one for yours.

## What you are given

| what | value / where | notes |
|---|---|---|
| `$MODEL_DIR` | the checkpoint the serving engine loads | read its config: layer count, attention type, MoE / MTP structure decide calls per step |
| `$IMAGE` | the serving image (engine + kernel libraries) | the e2e A/B and the in-image kernel A/B run here; the KF campaign may run in a closer or lighter image, but then you re-measure here |
| input handoffs | none declared | find the operator source yourself, in this order: (1) an `operator_workset` handoff for this model (package `operator_workset_extraction`), (2) a `kernel_profile` (package `kernel_profiling`), (3) neither: profile one live-shape step first (the minimum of `kernel_profiling`) or stop and report that no target can be chosen by time share |
| examples | `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`) | the retained operator Handoffs of this kind, listed below; `handoff:<id>` in this brief means that directory |
| sibling examples | `handoff:<id>` with no dir under `assets/examples/` | a canonical Wiki handoff in the source checkout; e.g. `workset-glm52-decode`, `kernel-profiling-overview`, `profile-e2e-live-server`, `tool-inprocess-step-bench`, `gemm-retune-decode` |
| Wiki serving evidence | in the Infera source checkout that exported this package, resolve `handoff:<id>` at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` | Decode-bound diagnosis, overlay integration, correctness gate and simulated-acceptance limitations. [kf-decode-overlay](../../../../handoffs/glm-5-2/kf-decode-overlay/README.md),  [bottleneck-localization](../../../../handoffs/glm-5-2/bottleneck-localization/README.md), [correctness-gates](../../../../handoffs/glm-5-2/correctness-gates/README.md), [sim-acceptance-waiver](../../../../handoffs/glm-5-2/sim-acceptance-waiver/README.md). |
| Kernel optimization | primary `agent-sys-kernel-forge` skill in the Infera checkout | required composition: [skill discovery and parent responsibilities](../forge-migration.md) |
| GPUs | the ones assigned to you; check each idle before use (shared machines) | a campaign needs 1 GPU of the target architecture; the in-image kernel A/B 1 GPU; the e2e A/B the deployment's GPUs. Too few for e2e: do the kernel part and set the e2e part `open` |
| your space | `$AGENT_SYS_MY_WORKSPACE` (`${WORK}`), `$AGENT_SYS_MY_LOGS` | task dirs, campaign repos, overlay, run logs; campaign state on storage that survives a node loss |
| your output | `$AGENT_SYS_OUTPUT_KERNEL_CAMPAIGN_RESULT` | one content dir (`README.md` + `items/`) |

The examples (read the parent first, then the child closest to your operator class):

| example | read it for |
|---|---|
| `kf-overlay-integration` | the parent: overlay mechanics (import hook, gates, CHECK, fallback, decision log), engagement audit, e2e A/B table, the six campaigns side by side, KF loop as it ran vs example 03, catalog record, upstream route |
| `kf-campaign-sparse-mla` | attention kernel with many short verify rows; timing mode (graph 3.1-3.6x vs eager 1.07-1.42x); gate calibrated to the incumbent; merge trap when porting upstream |
| `kf-campaign-indexer` | logits + top-k: score-based gate for a selection op, calibration by perturbation; the dispatcher above the target sent most served rows elsewhere |
| `kf-campaign-moe-mxfp4` | bandwidth-bound MoE: workset oracle wrong (13 dB), roofline directive, measured stream ceiling, steering a stalled campaign |
| `kf-campaign-fused-indexer` | time-share arithmetic before a campaign; module moved between images (silent no-op); integrated != best; draft-token count as a shape parameter |
| `kf-campaign-dcp-sparse` | layout-specific kernel (split-K + LSE merge); different-node comparison inside the spread; integrated before the campaign's best arrived |

## Compose the primary kernel skill

Read and use Infera's
[`agent-sys-kernel-forge` skill](https://github.com/AMD-AGI/Infera/blob/main/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md).
Invoke the installed skill when available; otherwise read
`$INFERA_REPO/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md` and follow its
matching mode guide. Use the same entry for campaign preparation, execution,
inspection, recovery and review. This package does not maintain those procedures.

Supply the serving contract defined below and consume the skill's reviewed
candidate, source/driver identities, per-case verdicts, review reports and
unchecked gates. The skill MUST consult the external
[AKLR KB](https://github.com/AMD-AGI/AKLR/blob/main/harness/skills/kernel-optimization-book/SKILL.md).
Retain its actual source/path, delivery, consultation and unanswered-question
evidence in the handoff; do not copy KB pages. This preserves the effective
evidence requirement of the former v2 task.

`FORGE_INPUT_MODE=workset` is the default; supply `MODEL_DIR`, `IMAGE` and the
existing Infera workset/production context. For `FORGE_INPUT_MODE=aklr`, pass
`AKLR_SCHEMA` or `AKLR_SCHEMA_FILE` to the skill's native AKLR mode and follow
its external upstream reference. Keep each input's measurement authority.
Serving-specific steps below apply only when a serving context exists. Without
one, record the skill's native result and set the serving/e2e outcome `open`,
explicitly stating that no serving gain was measured; model/image are optional.
External publication and KB edits follow the invoking task's authorization.

## Analysis before GPU hours

The historical GLM-5.2 campaigns used 6-8 GPU-hours plus agent time; serving A/Bs occupied the deployment for hours.
Before requesting a campaign or a costly serving check, combine three cheap sources until you can name what will happen, or the competing hypotheses
and what each predicts, and write them into `${WORK}/notes.md` first:

- **Code** (LSP / serena symbol tools on the in-image engine and kernel-library source): the symbol the engine calls
  at run time (module attribute or a name bound by `from ... import`), every **dispatcher above it** that can pre-empt
  it (GLM-5.2: `Indexer.forward_cuda` sent rows <= 48 to a fused path and returned before the target), row / batch
  caps, env flags that switch paths (`SGLANG_OPT_USE_TOPK_V2` routed top-k away from the KF kernel), every **forward
  mode** that reaches the entry (decode, target-verify, draft-extend, prefill-time batches), and the path per parallel
  layout (a DPA kernel was never called on a DCP decode).
- **Upstream**: `gh search prs --repo sgl-project/sglang "<op name> <arch>"`, the same in ROCm/aiter (or your
  engine / library), `gh pr list -R <repo> --search "<kernel file name> in:title,body" --state all`; release notes
  between your image and main. An open or merged PR may already beat your incumbent, or move the file you will patch
  (GLM-5.2: sglang #44322 changed the sparse-MLA file; #45112 moved the fused indexer module).
- **Traces and logs**: the step profile (op time share, calls per step), the scheduler log (per-rank running
  requests -> served shape buckets), a short smoke with the overlay's decision log.

Run the GPU step when its outcome discriminates between named hypotheses. If the arithmetic already settles it
(share x plausible speedup below the e2e noise band; incumbent within ~10 % of a measured byte floor; target never
reached in your forward modes or layout), record that verdict and move to the next operator instead of running.

## Success, stated so it can fail

All of these, in the handoff (bar proposed; no requester gave a number for a new model):

1. **Target justified before the campaign**: the operator's share of the live step, calls per step, served shape
   buckets, and the ceiling arithmetic `share x (1 - 1/expected speedup)` compared with the e2e noise band, written
   before any GPU campaign hour.
2. **Pristine == production, first-hand**: the task's pristine kernel reproduces the production op on the same
   inputs (bitwise, SNR at the incumbent's level, or identical selected sets for selection ops), and its time is
   anchored to the in-model per-call time.
3. **Kernel speedup re-measured outside KF**, in the serving image, in the execution mode production uses (CUDA-graph
   replay for a graph-captured decode), on every served shape bucket (not only KF's scored cases), with correctness
   per case; data-dependent ops (top-k, routing, sampling) also on captured real inputs.
4. **Engagement proven**: in the e2e server, per rank, decision lines show the candidate ran (`-> KF`) on the shapes
   that carry the time, with zero fallback exceptions or faults, and zero lines on legs that must not change.
5. **One-variable e2e A/B with a verdict**: the dryrun diff of the two launches is exactly the overlay mount + switches;
   the delta is stated against a measured noise band, with replicates or a crossed design; `status` is `kept` only if
   the step time and the score move beyond the band in the same direction. A neutral or negative result written up
   honestly passes this bar; an unproven gain does not.
6. **AKLR KB referenced**: external revision/paths, inner-agent delivery evidence,
   consulted references and unanswered questions are recorded.
7. **Reproducible**: `items/command` rebuilds the task, re-runs the kernel A/B and the e2e A/B with only `${MODEL_DIR}`,
   `${IMAGE}`, `${WORK}` and your own launcher placeholders set.

## STEPS

0. **Load the primary skill and bind this parent task.** Use the skill above and
   the selected input mode. Supply any existing source-session record and the
   parent's deployment/workset context. Keep source setup and campaign preflight
   in the skill; retain its evidence with this task's results.
   **Accept when:** the skill/input mode and parent acceptance contract are known,
   with no campaign launched before the target and oracle checks below.

1. **Choose the target by time share, from the live step.** From the workset or profile: per-op time share of the
   decode iteration (graph-on timing), calls per iteration, and the served shape distribution at the target
   concurrency (per-rank running requests from the scheduler log x rows per request = draft tokens). Then code-read
   the dispatch path (see "Analysis before GPU hours") and map each served bucket to the function that serves it.
   Compute the ceiling: GLM-5.2 fused indexer ~0.027 ms saved x 21 layers ~ 0.57 ms of a ~40 ms step, ~1.4 % vs a ~3 %
   spread (at 6 rows per request): the arithmetic predicted that no gain would be measurable; the -1.5 % at llr42
   (K3, 4 rows per request) is unexplained (`handoff:kf-campaign-fused-indexer`). Rank by time share x calls,
   never by "runs in most steps". Also check the leg is step-bound at all (see [bottleneck-localization](../../../../handoffs/glm-5-2/bottleneck-localization/README.md)): a decode
   waiting on transfer or admission gains nothing from a kernel.
   **Accept when:** a target card in `${WORK}/target.md`: production symbol (file:line in the image), dispatchers
   above it, forward modes and layout that reach it, share, calls per step, served buckets with their mass, the
   ceiling arithmetic and the noise band it must beat; or a written "no operator clears the band" with the numbers.

2. **Bound the headroom when the op may be bandwidth-bound.** Bytes per call from the shapes (weights + KV + scales
   streamed) divided by an **achievable** stream rate for that access pattern, measured with a 10-minute
   microbenchmark, not the spec sheet. GLM-5.2 MoE: spec 8 TB/s said "~1.3x left", the measured 6.70-6.74 TB/s
   ceiling said <= ~1.09-1.10x over the iter-8 incumbent (~1.2x over pristine). The campaign ended at 1.105x vs
   pristine with case times within ~1 % of iter 8, so that headroom was not consumed (`handoff:kf-campaign-moe-mxfp4`).
   **Accept when:** floor and incumbent are stated; if the incumbent is within ~10 % of the floor, the campaign is
   worth at most that: retarget, or run it with that cap written down.

3. **Provide the production contract to the skill.** Supply the production
   kernel identity and bytes, public signature and multi-stage glue, existing
   workset or native schema, reference/oracle evidence, served shape buckets and
   their mass, layout/forward modes and production timing mode. Keep scored and
   unscored serving buckets explicit. The skill's matching mode owns executable
   preparation; keep the workset's protected apparatus and baseline authoritative.
   GLM-5.2 campaigns scored bs 8-14 while the live decode used bs 4.6-5.4 per rank,
   and a fused-indexer candidate tuned for 6 rows/request was tried with 4; these
   are reasons to supply the observed distribution rather than a guessed case set.
   **Accept when:** pristine == production is proven first-hand and its per-call
   time is anchored to the live profile, or the discrepancy is explicitly open.

4. **Calibrate the gate from the incumbent, not from KF's default.** Measure the pristine kernel's own precision vs
   an fp32 reference: GLM-5.2 sparse MLA scored 26.5-27 dB, so the default 30 dB would reject production (gate 25).
   For selection ops, gate on reference scores at the returned set or exact set equality and calibrate by
   perturbation: a 30 dB indexer gate admitted recall ~0.85, so it went to 60 dB. Check the oracle itself: the
   workset MoE reference was 13 dB off production (wrong activation-quant rule) and was fixed before the campaign.
   **Accept when:** the gate, pristine value and calibration evidence are recorded
   in the production validation record supplied to the skill and linked from its
   result.

5. **Use the primary skill and collect its result.** Invoke
   `agent-sys-kernel-forge` with the contract and calibrated gates above.
   Preparation, launch, supervision, recovery and final review follow that skill;
   return to it when the campaign needs inspection or continuation.
   **Accept when:** its result identifies the exact reviewed candidate bytes/
   commit, source and driver identities, per-case verdicts, review reports,
   terminal outcome, external KB consultation evidence and unchecked gates.
   Preserve a no-improvement or incomplete result honestly. This result is input
   to the serving checks below, not a serving-speedup claim.

6. **Re-measure outside KF.** In order: (a) an independent check in a separate process (fresh inputs; if it
   disagrees, the 2x2 {workset, random inputs} x {graph, eager}: GLM-5.2 sparse MLA was 3.1-3.6x under graph replay
   and 1.07-1.42x eager, and production replays graphs); (b) a kernel A/B **inside the serving image**, same process,
   the overlay's `FORCE_ORIG` toggle timing the same patched entry point (kbench: `handoff:kf-campaign-indexer`
   `items/code/integration/kbench.py`), on every served bucket including unscored ones (the fused-indexer per-row
   kernel was slower than main at 30-48 rows KF never timed); (c) for data-dependent ops, captured real inputs
   replayed prod vs candidate per call (capture needs an eager decode: Python hooks do not run under graph replay;
   the capture round is not a perf number). Interleave candidates on the same node when comparing KF scores (MoE iter 8
   scored 1.068-1.093 on another node vs 1.097 recorded).
   **Accept when:** a per-bucket table prod vs candidate (ms, ratio, correctness) in the serving image, with the
   timing mode stated; any bucket where the candidate is slower or inexact is gated out or the kernel is not
   integrated.

7. **Integrate through a gated overlay, no engine edit** (`handoff:kf-overlay-integration` `items/code/overlay/`):
   a `sitecustomize.py` first on `PYTHONPATH` that execs the distribution's own `sitecustomize` first, then installs a
   meta-path import hook only when a switch is on; one patch per kernel with one switch each; gate = the validated
   envelope (shapes, dtypes, layout, env flags **and forward mode**, recorded one level up where the entry point
   cannot see it), else the original; exception -> log, disable that kernel for the process, run the original; one
   CHECK on the first eligible eager call; one decision line per (gate result, shape). Port the candidate to the
   serving image's imports and fields (they move between images) and keep the integrated version id separate from
   the campaign best. Register every module path the engine has used for the target class.
   **Accept when:** a smoke start shows per process `installed`, per target `patched`, `-> KF` decision lines,
   CHECK values and zero `RAISED` / `PATCH FAILED`; legs that must not change show zero overlay lines.

8. **e2e A/B, one variable.** Reference = the deployment the operator came from (a PD baseline or tuned stack handoff,
   or the launch command in the workset / profile); with no deployment, a single-server decode A/B with a decode
   bench tool (package `decode_bench_tool_build`), labelled as such. Dryrun both arms and token-diff argv + env: the
   diff is exactly the overlay mount + `PYTHONPATH` + switches (and any path flag the gate needs). Same node, or
   crossed over two nodes; replicate or alternate arms; fresh server per arm. Read score, qps, TPOT mean / p90,
   decode step p50, mean ISL (closed-loop mix drift was +2.8..+5.1 % with the GLM-5.2 overlay), TTFT, per-rank
   running requests, then map the decision lines onto the served batch histogram (which kernel served which share).
   **Accept when:** the ledger row has both arms' numbers, the noise band, the dryrun diff and the engagement map; a
   target with no `-> KF` line makes the run a replicate, not a test (GLM-5.2 llr22).

9. **Correctness beyond the kernel.** Simulated acceptance (common in perf runs) says nothing about model quality.
   Run what you can: real-acceptance accept length plus an eval that exercises the op (GLM-5.2: gsm8k barely exercises
   DSA because short contexts select every token; use long contexts), or the real-input replay of step 6c, or the
   historical correctness gate ([correctness-gates](../../../../handoffs/glm-5-2/correctness-gates/README.md)). If none ran, say "no end-to-end correctness evidence" in Result.
   **Accept when:** the handoff states which correctness evidence exists, at which level, with counts.

10. **Decide, record, write.** `kept` if the step time falls and score / qps rise beyond the band with engagement
    proven; `rejected` if worse beyond the band or slower even though faster in isolation; `neutral` inside the band;
    `void` if it never engaged; `open` if the e2e could not be run or did not separate. Record the integrated bytes'
    hash, both environments, activation evidence and confounders (a kernel-registry style record: kernel, versions,
    environments, runs with `reproducibility.missing`); a bundle's gain is never credited to one kernel. Note the
    upstream route (re-engineered PR, every dispatched shape re-validated). Stop every container you started.
    **Accept when:** the handoff is written ("What to write") and `items/command` is executable.

## When the parent task stops making progress

Return campaign execution or recovery questions to the primary skill. At the
parent level, re-read the target/share/headroom evidence when serving A/B rounds
remain inside noise or a candidate does not engage. The served shapes may have
moved, or a binding stage outside this kernel may dominate.

Choose among supplying a corrected production contract to the skill, integrating
a simpler reviewed candidate, selecting the next operator by time share, GEMM
retuning, an upstream kernel or a structural serving change such as fewer calls
per step, another decode layout or expert sharding. Record the decision and its
evidence in `${WORK}/notes.md` and the handoff's Open directions.

## Multi-round campaigns

The DeepSeek-V4.1-Flash decode procedure in Knowledge PR #22 used the following
screen. Agree on the workload, operator targets and serving bars before adapting
it to another deployment.

1. Carry the previous best patch and base tree into each operator's next round.
   Update its research brief. Stage the brief and captured inputs in the launcher,
   verify them before starting, and alert on a data wait lasting 15 minutes.
2. Independently remeasure each final revision against the production incumbent
   with a sealed harness, per served bin and with per-case correctness. Classify
   the measured speedup as `TARGET` (≥2×), `E2E-CANDIDATE` (≥1.5× and <2×) or
   `PACK-ONLY` (<1.5×). Record the cumulative speedup and its noise floor.
3. Replay the engaged bundle in Tool 3 at served graph buckets. Measure the
   full-step reduction directly. Use leave-one-out runs at the dominant bucket
   to assess each contribution, since their effects need not add up.
4. Before live A/B require at least 1.5× per selected operator and a bundle
   step reduction of at least 10%. Record requester authorization and a reason
   for any timing exception. Never waive correctness or widen the tested scope.
5. Decide separately for each operator whether the next round has a new,
   measurable hypothesis. Check inexpensive GEMM retuning first. For attention,
   include production-size KV pools and check expert routing again on the
   integrated build. Stop spending on an unchanged approach within noise.

## Traps (each one cost time on GLM-5.2)

**Additional historical DSv4.1-Flash observations from proposed knowledge changes.**

- **The driver must time the file Forge edits.** (DSv4.1-Flash mHC, 2026-11-24.) The exported `forge_driver.py`
  receives no `--impl`; it measures `<workset>/../<edit_target>` only when its workset dir is named
  `.infera_forge_workset` (else `E2E_FORGE_IMPL`, else the Definition's baseline). A hand-built workspace with the
  workset beside the engine timed the baseline against itself for 2 h: noise KEEPs of 1.01-1.02x and an agent stuck in
  NO_CHANGES "until the gate loads the edited file". Build the workspace with the skill's `30_run_forge.sh` /
  `prepare_forge_workspace.py` (which also git-excludes `/forge_experiments/`, else every candidate is reverted as an
  integrity violation), and check the first gate numbers move when the kernel file changes.
- **A KEEP is a search score; re-measure with the workset's own scripts and read the diff.** The same campaigns' Forge
  scores (1.14x, 1.05x warm starts; a 3.38x candidate) did not reproduce or failed correctness (Triton compile error
  on one shape) under `run_correctness.sh` / `run_performance.sh --impl`.
- **Start campaigns one at a time; a baseline measured during another campaign's start-up is wrong.** (DSv4.1-Flash
  mHC, 4 campaigns on one 8-GPU MI355X node, each on its own GPU, 2026-11-25.) Started together, Forge measured the
  pristine baseline 1.6-2.7x too slow in 3 of 8 starts (bf16 decode 0.0455 vs 0.017 ms; prefill 0.332 / 0.354 vs
  0.190 / 0.232 ms); restarted alone, every anchor matched the workset's own validation. A slow anchor inflates every
  speedup of the campaign (an unchanged-speed warm start scored 2.40x). Launch the next campaign only after the previous
  one logged `baseline_measured`, and compare each anchor with the workset's validation timing before trusting a score.
  The mechanism (concurrent JIT, profiling or host contention) was not isolated.
- **Step share is not time share.** The fused indexer ran in most decode steps and was ~1.4 % of the step; an exact
  1.36x kernel gave -1.5 % e2e (single run) (`handoff:kf-campaign-fused-indexer`).
- **The dispatcher decides what runs.** Rows <= 48 never reached the indexer target; the KF path engaged only at rows
  60-120 while 88-93 % of served samples were smaller (`handoff:kf-campaign-indexer`). An env default
  (`SGLANG_OPT_USE_TOPK_V2=true`) bypassed the KF top-k. Verify the active kernel at each served shape after changing that flag ([kf-decode-overlay](../../../../handoffs/glm-5-2/kf-decode-overlay/README.md)).
- **A switch is not an engagement.** A target module absent in the image (moved between versions) made a whole e2e
  round a silent no-op (llr22); DPA kernels did nothing on a DCP decode; an EP4 MoE fell outside the EP1 gate.
  Prove `-> KF` per served shape from the log (`handoff:kf-overlay-integration`).
- **Ungated forward mode faulted the GPU.** The KF top-k, called by a prefill-time batch (rows = 82) whose page table
  is not row-expanded, caused a GPU memory access fault; an earlier all-kernel server hung (same cause suspected).
  Gate on mode, not only on shape (`handoff:kf-campaign-indexer`).
- **Timing mode decides the speedup.** Graph 3.1-3.6x vs eager 1.07-1.42x for one kernel with a fixed host cost;
  the first independent check looked like KF over-claimed (`handoff:kf-campaign-sparse-mla`).
- **Synthetic data hides data-dependent paths.** A KF selector with a fixed 8,192-candidate buffer overflowed on 4/24
  real calls (0.20-0.28x, slow exact fallback) and was inexact on 1-3 rows in 10/24 calls (raw replay output; the pack-up notes say 11); the DCP decode got
  slower (TPOT 19.44 / 19.26 -> 21.51 ms indexer alone). The sibling non-DCP selector drops candidates above the cap
  silently, and its tie order is non-deterministic: compare sorted sets .
- **The oracle can be wrong.** The workset's MoE reference scored 13 dB against production; fix the oracle before
  gating a kernel on it (`handoff:kf-campaign-moe-mxfp4`).
- **Spec-sheet rooflines overstate headroom; drivers can be optimistic.** The MoE driver re-used one activation
  tensor (L2 hits the model does not get); measure the stream ceiling for the actual pattern.
- **Integrated != campaign best != upstream.** Sparse MLA integrated an import-adapted iter 14; the fused indexer
  integrated iter 4 while iter 10 was best; DCP sparse integrated iter 5 before iter 8 arrived; both upstream PRs
  (sglang #47276, #47278) are third versions (bf16 partials instead of fp8: KF's fp8 partials cost ~5 dB). Pin the
  hash in every number.
- **KF infrastructure.** Exit 0 after 3 orchestration errors; `forge_result.json` is not a finish flag; a resume
  script once stashed a live run's edits on another node (check the lock first); containers outlived their job and
  kept a campaign running; a watchdog read a heartbeat file mid-write and killed two campaigns; KF's write-protection
  hook refuses edits to the measurement files and some scratch writes (it worked as intended); an iteration's lesson
  field can hold a safety-classifier message instead of the plan: read the diff (`items/watchout` of
  `handoff:kf-campaign-moe-mxfp4`, `handoff:kf-campaign-dcp-sparse` (watchdog);
  lesson-field hygiene in `handoff:kf-campaign-sparse-mla` and `handoff:kf-campaign-fused-indexer`).
- **Comparisons across nodes are not comparisons.** Same-node run / node spread was ~3 %; a -2.5 % TPOT on another
  node stayed "open" (`handoff:kf-campaign-dcp-sparse`). Cross the arms or keep them on one node.
- **Merging into a moved upstream.** A 3-way merge put main's new epilogue into KF's new reduce kernel, the wrong
  function; diff each kernel function body after a merge (`handoff:kf-campaign-sparse-mla`).
- **Overlay side effects.** Shadowing `sitecustomize` drops the image's own setup unless chained; two servers
  initialising at once on one node failed `ncclCommInitRank` (start sequentially); rocprofv3 broke CUDA-graph
  capture of the server (in-server kernel times came from a torch profile of an eager server).
- **TTFT rose 1.0-1.8 s with the GLM-5.2 bundle on** (cause not established): read TTFT with every A/B, not TPOT only.

## What to write

Into `$AGENT_SYS_OUTPUT_KERNEL_CAMPAIGN_RESULT` (content type `reproducible`). The layout is what a reader or the next
campaign looks for; only what "What is checked" names is enforced. Fill what you measured, say what you did not.

    README.md                  the five agent_sys sections, prose directly under each `##` before any `###`:
                                 ## Purpose        operator, model, layout, why this target (share, calls), the chain
                                                   covered, transferability tag, one-paragraph takeaway
                                 ## How to run     primary skill invocation/result, gate calibration, re-measurement,
                                                   overlay gates, e2e A/B protocol, decision rule
                                 ## Result         KF iterations (kept, plan, score), best vs integrated version ids,
                                                   verification ladder (independent, in-image per bucket, real
                                                   inputs), engagement map, e2e table (run, reference, value, delta,
                                                   band, concurrency, layout, status, evidence), status
                                 ## Environment    hardware, campaign image, serving image as `${IMAGE}` + upstream
                                                   commits, KF commit, model as `${MODEL_DIR}`
                                 ## Watch out      simulated acceptance, single runs, confounds, what was not proven
                               recommended: ## Open directions (not tried / not isolated, flip conditions on another
                               model, structural alternatives, the cheap analysis before a GPU run), ## Related
                               (`handoff:<id>`)
    items/result/summary.json  `status` (checked) plus the keys below
    items/result/*.csv         iterations, verification, e2e rows (recommended)
    items/env/environment.md   required item: variable-form environment, no secret values
    items/code/                skill-produced task/candidate evidence, production VALIDATION.md, best patch
                               (`<op>.kf-iter<N>-<hash>.forge.patch`), overlay excerpt for this kernel; no data dumps,
                               no file > 1 MB
    items/command              executable bash (chmod +x): reproduce the skill result -> re-measure -> overlay e2e A/B ->
                               engagement read-out; placeholders `${WORK}` `${IMAGE}` `${MODEL_DIR}`; faithful to what
                               ran even if it needs your launcher to run cold

| summary.json key | content |
|---|---|
| `status` (checked) | `kept`, `rejected`, `neutral`, `void` or `open` |
| `node_id`, `title`, `kind` | kebab-case id (e.g. `kf-campaign-<op>`), one line, `kernel_campaign_result` |
| `operator` | production function, calls per iteration, share, shapes, scored / unscored cases, served buckets |
| `campaign` | Hyperloom revision, plain backend, input mode, gate + reason, GPU, dates, kept rounds, best and integrated versions, terminal reason |
| `aklr_kb` | external AKLR revision/skill paths, inner-agent delivery evidence, consulted references and unanswered questions; no copied pages |
| `kernel_ab` | per-bucket prod vs candidate in the serving image, timing mode |
| `e2e` | reference, value, delta, noise band, replicates, engagement summary, simulated or real acceptance |
| `transferability`, `evidence` | `[agnostic]` / `[arch:<class>]` / `[specific]`; `experiment`, `code-read`, `second-hand`, `inference` or `mixed` |

## What is checked

Light on purpose; it catches a handoff nobody can use, nothing more. Passing it says nothing about whether your
numbers are right. Polishing wording, line counts or optional keys is waste: spend the effort on one more
discriminating measurement or an honest Open directions.

- `check_kernel_campaign_result`: `items/result/summary.json` parses and has `status`; no template text in prose; no
  literal secret values in any file.
- agent_sys itself: the five README sections (Purpose, How to run, Result, Environment, Watch out) with prose directly
  under each `##`, the `env` item, and one of `items/command` / `items/script` with the executable bit (a missing one
  fails at seal; the self-check below does not test it).
- Optional self-check: in a scratch dir under `${WORK}`, write `inputs.json` = `["kernel_campaign_result"]`,
  `materials.json` = `{"kernel_campaign_result": "<output dir>"}`, `args.json` =
  `{"forbid_placeholders": true, "forbid_secrets": true, "json_files": {"items/result/summary.json": ["status"]}}`, run
  `python3 $AGENT_SYS_TASK_PACKAGE/assets/lib/handoff_check.py` there and read the PROBLEM lines of
  `validator_report.txt`.

## Hard limits (safety and truth)

- Delete nothing outside `${WORK}`; no recursive delete with a variable target; named paths only.
- Use only GPUs you checked idle and containers you started (own name prefix, `docker stop`, logs saved first); the
  machines are shared. Never point KF's `--workspace` at an engine tree another task or the live deployment uses.
- No kernel gain claimed without engagement proof on the served shapes; simulated-acceptance numbers are labelled as
  speed only, never as correct output.
- No secret values, people's names, internal host names, cluster names or registries in the handoff: `${WORK}`,
  `${MODEL_DIR}`, `${IMAGE}` + upstream commits, "a teammate".
- Leave the examples, the Wiki evidence and the task package unchanged.

## Guidance (not gates)

- GLM-5.2 numbers are priors; one variable per e2e run when you want to attribute a delta, labelled when not.
- Analysis first (code via LSP / serena, gh issue / PR search, traces); a GPU hour when it discriminates.
- A negative or neutral result with its cause is a full result: the fused-indexer and DCP-indexer handoffs are among
  the most useful of the set.
- When the campaign or the e2e stalls, step back (section above) instead of adding hours to the same plan.

Historical examples retain repository-relative source locators, including original author directories and script names. For new Handoffs use role names, portable paths and neutral filenames.
