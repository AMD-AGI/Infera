# kernel_profiling — rank a new model's decode (and prefill) time by phase, operator and shape; answer the layout / ISL / batch questions with decode-bench sweeps

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

You profile a NEW model at kernel/operator level, offline with a decode bench and on a live serving stack, and write
two handoffs: a `kernel_profile` (where the step time goes, per phase, with shapes, the communication share, what you
could not see, and the targets it suggests) and a `decode_bench_sweep` (one layout / ISL-mix / batch question answered
with a designed sweep). The ranked, shaped table is what operator extraction, KernelForge (KF) and GEMM retune consume
next; a wrong batch, an invisible phase or a double-counted row there sends weeks of kernel work to the wrong place.

The method is the one distilled from the GLM-5.2 work (MXFP4 MoE + DSA sparse MLA + MTP/EAGLE on MI355X, SGLang ROCm
images): `handoff:kernel-profiling-overview` is the decision guide, read it first. GLM-5.2 numbers are priors, not
rules. What transferred was the method (time from graph-ON runs, identity and shapes from an eager twin, kernels
counted per graph launch, comm reported as its own line, deterministic gates, shuffled sweeps); the shares did not.

## Analysis before GPU hours

A model start costs minutes to ~15 min (cold JIT + graph capture: 823.9 s cold vs 62.2 s warm on one GLM-5.2 point,
`handoff:sweep-tp4-noep-dpa`), a live window costs a full serving run. Reading costs minutes. Before each costly run,
combine three cheap sources until you can say what the run will show and why it is needed:

- **Code** (LSP / serena `find_symbol`, `find_referencing_symbols`, or `grep -rn` in the image's site-packages): which
  attention backend the verify / draft-extend forwards dispatch to (`speculative_attention_mode`, the model's
  `dispatch_attn_forward_method`), the graph-replay gate and DP padding rule, which flags reach which kernel (shape
  gates, fallbacks, kernel tables), where `DeviceTimer` / `profile_range` / the server profiler are wired. On GLM-5.2
  the pre-run gate read predicted one candidate kernel PR's decline before any GPU run, and a C++ kernel-table lookup
  the Python read missed explained another's abort (`handoff:profile-pr51-50-54-c256`).
- **Upstream**: `gh search issues` / `gh search prs` on sgl-project/sglang, ROCm/aiter, ROCm/rocm-systems for the top
  kernel names, the backend flags, graph-profiling visibility (`GRAPH_PACKET_CAPTURE`, sglang #31545, rocm-systems
  #13882 / #14586) and your model class; release notes between the image's commits and upstream main.
- **What you already have**: the live decode log (per-DP-rank running requests, step time), `server-info` JSON,
  `/metrics`, an earlier trace, the GEMM fallback lines (`not found tuned config` for a16w16; `using 2stage default`
  for fused MoE on older aiter, silent on newer aiter, where a collection-only `AITER_ONLINE_TUNE=1` pass lists them).

Run when the result discriminates between named hypotheses; write the hypothesis and the expected reading into your
log before launching.

## What you are given

| what | value / where | notes |
|---|---|---|
| `$MODEL_DIR` | the checkpoint | read `config.json` first: layers, attention type (MLA / GQA / sparse), MoE (experts, top-k, shared), MTP / draft head, dtypes |
| `$IMAGE` | the SGLang serving image | record its sglang / aiter / torch / ROCm commits and versions in `items/env`; code paths are read from THIS image, not from an upstream checkout |
| the machine | the GPU host this task runs on | shared: check every GPU you intend to use is idle (`rocm-smi --showpids --showmeminfo vram`, `docker ps`) before every point, not only at setup |
| a live deployment | only if the requester gives one (URL / logs), or a `serving_baseline` handoff of this model from the [serving optimization workflow](../../../../workflows/serving-optimization/README.md) | without one, the live part is a single decode server you launch yourself (fake-input decode, `handoff:tool-fake-input-decode`); say so in the handoff |
| a decode bench | a `decode_bench_tool` handoff for this model if the requester gives one (package `decode_bench_tool_build`) | otherwise port the in-process whole-step bench of `handoff:tool-inprocess-step-bench` (the code ships in the `decode_bench_tool_build` package and is linked from [tool-inprocess-step-bench](../../../../handoffs/glm-5-2/tool-inprocess-step-bench/README.md)) or use the fake-input server for serving-level questions; `handoff:decode-bench-tools-overview` picks the tool by question |
| examples of this package | `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`) | `handoff:<id>` below means this dir: `kernel-profiling-overview` (parent), `profile-ep8-c256-decode`, `profile-pr51-50-54-c256`, `profile-decode-side-prefill-shapes`, `profile-e2e-live-server`, and the sweeps `sweep-tp4-ep4-dpa`, `sweep-tp4-noep-dpa`, `sweep-tp4-highconc-ep`, `sweep-tp8-ep8-vs-ep1`, `sweep-isl-300k-fraction-c64`, `sweep-isl-500k-fraction-c48`, `sweep-heterogeneous-isl-batch` |
| sibling examples | `handoff:tool-*`, `handoff:decode-bench-tools-overview`, `handoff:workset-glm52-decode`, `handoff:kf-*`, `handoff:gemm-retune-*` | shipped with their own packages (`decode_bench_tool_build`, `operator_workset_extraction`, `kf_kernel_optimization`, `gemm_retune`) under `assets/examples/<id>/`; canonical handoffs linked from the Wiki in the source checkout |
| Wiki serving evidence | in the Infera source checkout that exported this package, resolve `handoff:<id>` at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` | Timing attribution, logs and queue-state diagnosis. [decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md), [kernels](../../../../handoffs/glm-5-2/kernels/README.md), [misc](../../../../handoffs/glm-5-2/misc/README.md), [analysis-toolkit](../../../../handoffs/glm-5-2/analysis-toolkit/README.md), [bottleneck-localization](../../../../handoffs/glm-5-2/bottleneck-localization/README.md), [measurement-discipline](../../../../handoffs/glm-5-2/measurement-discipline/README.md). |
| ready-made scripts | inside the examples' `items/code/` | graph-visibility probe and device-kernel row classification (`profile-ep8-c256-decode`), backend gate (`profile-pr51-50-54-c256`), shape recorder + join (`profile-decode-side-prefill-shapes`), per-launch kernel count, step breakdown, idle gaps, node probe (`profile-e2e-live-server`), ragged-ISL spec (`sweep-heterogeneous-isl-batch`) |
| your space / outputs | `$AGENT_SYS_MY_WORKSPACE` (`${WORK}`), `$AGENT_SYS_MY_LOGS`; `$AGENT_SYS_OUTPUT_KERNEL_PROFILE`, `$AGENT_SYS_OUTPUT_DECODE_BENCH_SWEEP` | one content dir per kind (README.md + `items/`) |

## Success, stated so it can fail

Bar proposed (the requester gave no number for a new model). The `kernel_profile` succeeds when all hold:

1. **Visibility accounted for**: for every graph / phase of one decode step (MTP: draft, target verify, draft extend;
   no MTP: one graph) you recorded kernels per graph launch; every phase is either visible with a plausible count
   (about one kernel per graph node per replay) or named as invisible with its time taken from another source
   (DeviceTimer, eager twin, packet-capture-off run) and labelled so.
2. **The table explains the step**: device-kernel sum per step vs the measured graph-ON step (or DeviceTimer bracket)
   is stated as a number; a gap above ~10 % is either explained or listed as open. A table with no such comparison
   fails.
3. **Right operating point**: the profiled per-rank batch and context sit at measured support points of the serving
   batch / context distribution (from a live decode log or the requester's target), and that distribution is in the
   handoff. A batch picked without either fails (GLM-5.2: offline B = 4/rank vs live ~10-12/rank; a workset assumed
   ~9/rank where a later stack served 4.6-5.4/rank, `handoff:kernel-profiling-overview`).
4. **Ranked, shaped, split**: per-phase shares; ops / kernels ranked from graph-ON device-kernel rows only; shapes and
   launching op for the ops covering ~80 % of kernel time, from an eager twin at the same (B, context); communication
   share as its own line.
5. **Targets with ceilings**: each suggested target names its reachable share of the live step and the downstream
   route (operator extraction / KF, GEMM retune, backend or layout change, host-side fix).

The `decode_bench_sweep` succeeds when: the question and a predicted direction were written before the first point;
point order was shuffled; every point passed the bench's deterministic gate (or is excluded and listed) with args read
back and tenancy captured; the requested kernel backend was proven engaged per point; a noise floor was measured
(>= 3 repeats of one point in the same window) and the conclusion says which contrasts clear it, quoting an ordering
where magnitudes do not.

## STEPS

0. **Preflight.** GPUs idle and stay yours (`rocm-smi --showpids --showmeminfo vram`, `docker ps`, no orphan
   `docker exec` children from earlier runs); `$IMAGE` present; `$MODEL_DIR` readable from inside a container; disk
   space for traces (a `with_stack` trace was 16.7 MB for 2 iterations); `$AGENT_SYS_TASK_PACKAGE/assets/examples/
   kernel-profiling-overview/README.md` readable; a decode bench reachable (steps 2, 4 and 5 need its code, incl.
   `--profile-start-step` and `--shape-capture-step`): a `decode_bench_tool` handoff from the requester, or
   the public Wiki example at `$INFERA_REPO/agent_sys/inference_wiki/tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench`.
   **Accept when:** the GPU, image, weights, disk and bench checks are logged in `${WORK}/preflight.txt`; a missing
   example dir is reported, not worked around silently; with no bench reachable, report it and stop (or run the
   `decode_bench_tool_build` package first).

1. **Pin the operating point and the per-rank rows (no GPU).** From the live deployment (if any): `server-info` JSON
   (TP / DP / EP, spec steps / draft tokens, KV dtype and page, attention backends, captured decode graph batch list),
   and the per-DP-rank running-request and context distribution at the target concurrency from the decode log. Then
   write per rank: verify / extend rows T = draft_tokens x B, MoE rows after any DP gather (GLM-5.2: G = dp x T), which
   attention backend each forward mode uses, which ops depend on context, and the graph batch each B snaps to (DP
   attention pads every rank to the max). Fit the log step model (step = fixed + slope x busiest-rank running; a
   teammate's GLM-5.2 fit: 25.8 ms + 1.09 ms x running, second-hand) so you know how much a kernel table must explain.
   **Accept when:** `${WORK}/operating_point.md` holds the distribution (or the requester's stated target, marked as
   such), 1-3 chosen (B, context) support points, the row algebra and the step-model fit.

2. **Get a working bench and prove it measures what you think.** Use the given `decode_bench_tool` or port the
   in-process whole-step bench (`handoff:tool-inprocess-step-bench`: its per-model coupling points are `server_cli`
   defaults, KV fill and layout check, worker construction order, DP / graph-gate field names, graph-counter targets,
   draft bootstrap fields). Run its unit tests and one smoke point.
   **Accept when:** the smoke point passes the deterministic gate (realized accept length and iteration count equal to
   the values a uniform run of THIS configuration produces), graph replay counters equal the measured iterations for
   every runner (a renamed gate once made "graph ON" run eager: `handoff:profile-decode-side-prefill-shapes`), the
   resolved server args are read back from the run, and the requested backends are proven engaged
   (`items/code/assert_decode_backend.sh` of `handoff:profile-pr51-50-54-c256`, or a kernel-histogram count).

3. **Visibility check before choosing any target.** (a) the model-free graph probe (`graph_visibility_probe.py`,
   1 GPU, seconds); (b) one short graph-ON window on the real stack, then count kernels per `hipGraphLaunch` for every
   graph (`dtrace_graph_launch.py` of `handoff:profile-e2e-live-server`; its 3-launches-per-step indexing assumes MTP).
   If a graph shows 0: one collection-only run with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` set before process start (a
   teammate's result on the live verify graph, second-hand; the parser is case-sensitive, so `TRUE` disables capture
   just like `0`: write `0` / `1`), and a `rocprofv3 --kernel-trace -- <cmd>` launch (not attach; attach wrote nothing
   on GLM-5.2) as a cross-check, paired with `=0` (rocprofiler-sdk kernel tracing is reported to crash graph replays
   on ROCm 7.2.0 with packet capture on, ROCm/rocm-systems#14586, issue read).
   **Accept when:** every graph has a count, and each invisible one has a named alternate source for its time.

4. **Graph-ON time ranking at each support point.** Window of 5-10 measured iterations mid-run at the mean context
   (`--profile-start-step` around half the iterations), rank 0 plus one spot-check rank; DeviceTimer per runner for
   phase shares; rank `top_by_self_device_time_device_kernels_only` (annotation rows like `step[TARGET_VERIFY ...]`
   double-count; `top_ops_row_classification.py`).
   **Accept when:** gates of step 2 pass on the profiled run, `is_performance_measurement: false` is in its metadata,
   and the kernel sum vs DeviceTimer bracket gap is written down.

5. **Identity and shapes from an eager twin** at the same (B, context), same container, back to back, not
   concurrently: `record_shapes` window, the shape recorder for Triton / TileLang launches that bypass the dispatcher
   (`shape_capture.py`, `--shape-capture-step`), a 2-iteration `with_stack` run for generic names. Decompose
   aggregates (`main_kernel`, `ncclDevKernel_Generic_*`) by launch signature, join on (phase, kernel name)
   (`kernel_shapes.py`, `join_hot_shapes.py`). Never take time from eager (verify 1.56x slower eager on GLM-5.2).
   **Accept when:** the ops covering ~80 % of graph-ON kernel time have launching op + shapes; the uncategorized
   bucket and the top kernels of each category are printed and look right.

6. **Live window (collection-only).** On the live deployment (or your decode server): free reads first (L0 logs, L1
   `/metrics`, L2 node probes, L3 py-spy after "fired up"), then SGLang `POST /start_profile` (decode ~40 steps in the
   steady window, prefill 20-30 steps in a separate window or run), copy traces, count kernels per launch first, then
   step breakdown and idle gaps (`trace_step_breakdown.py`, `kineto_gaps.py`). Compare the live per-phase split with
   the bench table at the matching batch.
   **Accept when:** live vs bench per phase is compared, or the reason it could not be (no deployment, invisible
   graph) is recorded; no score is quoted from a profiled run.

7. **Communication, ceilings, targets.** Sum collective kernels per step as its own line; check contamination
   (profile alone; a concurrent job inflated a DP all-gather from 8.5 % to 45.3 % of verify); on pipeline stages
   collective time can be waiting for the peer. For each candidate op: calls / iteration x reachable saving, scaled by
   the phase's share of the live step; a change whose reachable share is below the noise floor is not testable end to
   end (one GLM-5.2 kernel PR had a 0.31 % ceiling). Read the GEMM fallback lines at the operating point (`not found tuned
   config`, and `using 2stage default` for fused MoE where the aiter build prints it) as a free shape list for GEMM
   retune.
   **Accept when:** the ranked target list carries share, ceiling, shapes and route for each row.

8. **Sweeps that change a decision.** Pick 1-3 questions whose answer changes a deployment or kernel choice (EP on /
   off, attention DP vs TP, TP size, batch support points, long-ISL share, ragged batches). Design: same node, same
   container, one variable, shuffled point order, `--max-running-requests C` passed explicitly, each share an exact
   number of requests per DP rank, a same-KV-reservation control when ISLs differ, args read back after every point,
   tenancy captured before and after; ABBA with n >= 3 for any contrast you will quote.
   **Accept when:** each sweep has its question, prediction, design, table with gate status per point, noise floor and
   conclusion (ordering vs magnitude) in your log.

9. **Step back when progress stalls.** Triggers: two attempts at making a graph visible failed; three sweep points or
   contrasts in a row land inside the noise floor; the kernel table still leaves > ~10 % of the step unexplained after
   one gap analysis; or every ~4 GPU-hours regardless. Then stop extending the current line and re-ask which decision
   the next measurement changes. Alternatives that GLM-5.2 used or left open: an offline graph-ON table at the live
   batch instead of a blind live trace; the per-op micro-bench calibrated to a graph full-step time
   (`handoff:tool-perop-microbench`); a log-only step model plus offline tables; `rocprofv3` launched with the
   process (with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`, collection-only, as in step 3); reading py-spy and idle gaps first when the step is host-bound; profiling the two ends of a sweep to
   attribute it instead of adding points.
   **Accept when:** the log shows when you stepped back, why, and what you chose instead.

10. **Write both handoffs** (below), stop every container you started, and leave the GPUs as you found them.
    **Accept when:** both content dirs meet "What is checked" (`summary.json` with `status`; the five README sections
    with prose; `items/result`, `items/env` and an executable `items/command`), every container you started is
    stopped, and `rocm-smi --showpids --showmeminfo vram` matches the readings in `${WORK}/preflight.txt`.

## Traps (each one cost time on GLM-5.2)

- **A whole phase missing from a trace with no error**: offline draft-decode graph (1580 vs 1660 `main_kernel`), live
  target-verify graph (0 records for a whole campaign), DCP4 verify 1 of 20 launches. Count per launch before reading
  any share (`handoff:kernel-profiling-overview`, `handoff:profile-e2e-live-server`).
- **The two packet-capture readings conflict**: the offline bench README says "do not set
  `DEBUG_CLR_GRAPH_PACKET_CAPTURE`" (model-free probe, 15/15 identical); a teammate's `=0` made the live verify graph
  visible (1,937 kernels per step, second-hand). They were measured on different graphs; test on yours, collection-only.
- **Eager timing is not graph timing** (verify 51,738.2 vs 33,079.6 us/iter, `handoff:profile-e2e-live-server`;
  graph OFF wall +42.3 % at C256 with kernel self time -2.4 %, `handoff:profile-ep8-c256-decode`). Eager is for
  identity and shapes.
- **Late end timestamps inflate per-op sums** (a teammate's traces, second-hand: a 64 KB HtoD copy read as "200 ms");
  clip each op's end to the next op on the same stream and check per-stream sum <= window before step 4's
  kernel-sum vs step comparison (`handoff:profile-e2e-live-server`).
- **Generic names hide the answer**: before decomposing `main_kernel` (two sparse-MLA launches per DSA layer) the
  table said "communication is largest"; after, attention was. Regex buckets misattribute (`coop_topk_kernel` -> MoE).
- **Requested backend is not executed backend**: the published "FlyDSL" baseline had run TileLang all along (0
  engagements, 16 declines); absence of a log line is not evidence; one shape produced silent fallback, logged
  fallback and hard abort (`handoff:profile-pr51-50-54-c256`).
- **Verify may not run decode kernels**: with `speculative_attention_mode=prefill` verify and draft-extend go through
  the prefill attention backend, so a decode-kernel profile misses them (`handoff:profile-decode-side-prefill-shapes`).
- **Wrong batch, wrong targets**: KF campaigns were scored on bs 8-14 from an assumed distribution while a later live
  stack ran bs <= 8 in 88-93 % of samples; shares moved between operating points (bs 4 / ISL 110K vs bs 8-14 /
  ISL 155-230K: MoE 27.4 -> 24.6 %, indexer 5.1 -> 12.4 %, `handoff:profile-decode-side-prefill-shapes`).
- **Profiling perturbs**: a profiled live replicate scored -6.6 %; a prefill trace save stalled PP stages 45-49 s;
  never profile beside another job.
- **Hidden caps and silent args**: the pinned SGLang reset `max_running_requests` to 48 under speculative decoding
  (48 // attn_dp_size request slots per rank), which looked like a memory ceiling and was not
  (`handoff:sweep-tp4-noep-dpa`); a multi-line `COMMON` string inside `ssh "..."` dropped four flags and the runs
  still passed every gate (`handoff:sweep-isl-300k-fraction-c64`); the tuned GEMM CSVs are part of the configuration:
  relocating a root-owned config dir for a non-root container must copy them byte-for-byte, an empty dir silently
  changes GEMM kernel selection (`handoff:sweep-tp8-ep8-vs-ep1`). Read the resolved config back after every point.
- **Process hygiene on shared hosts**: a `docker exec` killed by an outer timeout leaves the run alive (two orphans
  held a GPU for 49 min); `pkill -f` matched its own shell; a stale torch JIT FileBaton lock hung runs ~28 min
  (`handoff:sweep-isl-500k-fraction-c48`); `--enable-profile-cuda-graph` writes a pickle into the CWD (EPERM as
  non-root); never `tail` a runtime log with multi-MB single-line progress bars; graph capture is slow and silent
  (do not kill a quiet point before ~30 min).
- **Sweep confounds**: ascending order makes drift collinear with the effect; cross-node arms add up to ~1 % spread;
  a mixed-ISL batch reserves KV as if all were longest (640512 -> 2480128 tokens); a byte-identical control once
  differed by 4.75 %. Quote orderings until the floor is measured.
- **Simulated acceptance is speed only**: bench gates prove the same logical work ran, not correct output.

## What to write

Only `status` in `items/result/summary.json` is checked; the rest is what the next task (operator extraction, KF,
GEMM retune) reads. Fill what you measured, say what you did not. Mirror the examples' layout.

### 1. `$AGENT_SYS_OUTPUT_KERNEL_PROFILE` (content type `reproducible`)

    README.md                  ## Purpose        what was profiled, tool + profiler, transferability, takeaway
                               ## How to run     the procedure as executed, gates, decision rules
                               ## Result         operating point + batch distribution; per-phase split; ranked
                                                 ops/kernels with shares and shapes; comm share; kernel sum vs
                                                 step; visibility table per graph; ranked targets with ceilings
                               ## Environment    image commits, ROCm / torch / profiler versions, topology
                               ## Watch out      caveats: invisible phases, single runs, simulated acceptance
                               ## Open directions what was not seen or isolated, flip conditions, the cheap
                                                 analysis before the next GPU run
                               ## Related        handoff:<id> links
    items/result/summary.json  status (+ recommended keys below)
    items/result/*.csv         the ranked table(s) and per-phase shares
    items/env/environment.md   variable-form environment; no secret values
    items/command              executable bash (chmod +x) that reproduces the profile; placeholders fine
    items/code/                the scripts you used or changed (small files only)

`status`: `info` (a measured profile), `method`, `open` or `void`. Recommended keys (as in the examples): `node_id`,
`title`, `kind`, `parent`, `transferability`, `evidence`, `tool`, `profiler`, `operating_point`, `headline`,
`phase_shares`, `not_visible`, `targets_suggested`, `knobs`, `lessons`.

### 2. `$AGENT_SYS_OUTPUT_DECODE_BENCH_SWEEP` (content type `reproducible`)

Same README sections; `## Result` holds the question, prediction, design (order, gates, controls), the table (point,
run order, value, delta vs reference, gate status, node) and the conclusion. `items/result/summary.json` with
`status` (`kept`, `info`, `open`, `void`) and recommended `question`, `design`, `headline`, `runs`, `noise_band`,
`replicates`, `lessons`; `items/result/<sweep>.csv`; `items/env/`; `items/command`. One sweep per handoff is the
kind; further sweeps go under `## Sub-items` in the same README with their own tables.

## What is checked

A minimum bar, kept light on purpose; passing it says nothing about whether the numbers are right. Polishing
wording, line counts or optional keys to look complete is a waste of time better spent on one more discriminating
measurement.

- `check_kernel_profile` / `check_decode_bench_sweep`: `items/result/summary.json` parses and has `status`; no
  template text in prose; no literal secret values.
- agent_sys itself (the handoff store) wants the five README sections Purpose / How to run / Result / Environment /
  Watch out, each with prose directly under its `##` heading, the `result` and `env` items, and one of
  `items/command` / `items/script` with the executable bit set.

## Hard limits (safety and truth)

- Delete nothing outside `${WORK}`; no recursive delete with a variable target; named paths only.
- Touch only containers and processes you started (own name prefix; `docker stop`, logs saved first); use only GPUs
  you checked idle; never preempt someone else's work without the requester's explicit word.
- A profiled run is never quoted as throughput; simulated-acceptance numbers are labelled and never presented as
  correct output; second-hand numbers are marked second-hand.
- No secret values, people's names, internal host names, personal paths or internal registries / image tags in a
  handoff: `${MODEL_DIR}`, `${IMAGE}` plus upstream commits, `${WORK}`, `<node>`.
- Leave the examples and the task package unchanged.

## Guidance

- Cheapest instrument that answers the question first: logs and counters, then a boundary timer, then a trace.
- Time from graph ON, identity from eager, joined on (phase, kernel); count kernels per launch before any share.
- Profile at the measured live batch; re-take the table after any stack change that moves the batch or the rows
  (MTP depth, layout, admission).
- One variable per sweep, shuffled order, gates on every point, a measured noise floor before magnitudes.
- When a line of work stops paying (step 9), change the question or the instrument, not the number of points.

## Served vLLM shape capture

A draft follow-up from the DSv4.1 PD profile found decode shapes absent when
the Torch profiler ran with shape recording disabled and graph replay enabled.
Enable `record_shapes` or instrument the operation entry points in the matched
steady window. Record whether the live path supplied each shape. Where it did
not, the campaign used synthetic in-process captures and preserved that
provenance. Revalidate the shapes against live dispatch before weighting the
workset.

Historical examples retain repository-relative source locators, including original author directories and script names. For new Handoffs use role names, portable paths and neutral filenames.
