# operator_workset_extraction — turn a decode kernel profile of a new model into an operator workset a kernel optimizer can work on

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

You take the decode leg of a new model at its live operating point, attribute its iteration time to operators, and
publish an **operator workset**: per operator a definition (axes, dtypes, inputs/outputs), the shapes it is called
with and how often, the probability of each shape under the LIVE batch distribution, its share of the decode
iteration, a reference implementation proven equal to the production kernel, a calibrated tolerance, and a harness
that times it the way the model calls it. The consumer is a KernelForge campaign (`kf_kernel_optimization`) or a
human kernel engineer; they will spend GPU-days on whatever your shares and shapes say matters.

The method is the GLM-5.2 decode workset's 8-step recipe (`handoff:workset-glm52-decode`), extended here with the
pieces it skipped or did late (live batch distribution, kernel path per row range, ranking, reference == production),
hence steps 0-10 below. It produced 13
definitions / 80 workloads covering 75.1 % of attributed decode-iteration kernel time and fed three KF campaigns. It
also got the one input that decides everything wrong: it ASSUMED ~9 requests per rank, the campaigns tuned and scored
bs 8-14, and the live decode later ran 4.6-5.4 per rank with bs <= 8 in 88-93 % of samples. Its MoE reference passed
"executes on every workload" and still scored 13 dB against production. Those two lessons shape the steps below. The
GLM-5.2 operator list, shares and thresholds are priors from one model ([arch:MTP], [arch:DSA], [arch:MoE, MXFP4]);
the recipe, the attribution method and the traps are [agnostic].

## Analysis before GPU hours

A measured support point costs ~10-16 min of a 4-GPU decode leg (weight load, graph capture, profiled window); a
wrong batch model or a wrong kernel-path assumption makes every point void. Before any GPU run, combine three cheap
sources until you can say which kernels run at which row counts in which forward mode:

- **Code** (LSP / serena symbol tools on the in-image SGLang / aiter / model source): the model's forward per mode
  (decode, target-verify, draft-extend, draft-decode for MTP models; GLM-5.2's verify and extend took the PREFILL
  attention path, `deepseek_v2.py:dispatch_attn_forward_method`); each hot op's dispatch for thresholds that switch
  kernels by row count, mode, page size or parallel layout (GLM-5.2, on images later than the one the workset matched:
  `Indexer.forward_cuda` sends 1..48 rows of
  DECODE / TARGET_VERIFY to a fused gfx950 indexer and returns before the paged path the workset described); the DP
  padding rule and the CUDA-graph runner's captured batch list (`DpPaddingMode`, max-DP-batch logic); the production
  quantizer of every quantized op.
- **Upstream**: `gh search prs` / `gh search issues` in sgl-project/sglang, ROCm/aiter and flashinfer-ai/flashinfer-bench
  for the op name, its kernel and your arch (e.g. `gh pr list -R sgl-project/sglang --search "<kernel> gfx950" --state
  all`); existing flashinfer-bench definitions of the op (GLM-5.2's indexer followed upstream
  `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64` with 32 heads); kernels already replaced upstream since your image.
- **Logs / traces / metrics you already have**: the live decode log or `/metrics` at the target concurrency (per-rank
  running requests -> batch histogram), the running server's resolved args, an existing `kernel_profile` handoff
  (`handoff:kernel-profiling-overview` and its instances), the PD campaign's decode step anatomy ([decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md)).

Run a support point when it measures something the analysis cannot settle (time per op at a row count you will
score). If the analysis shows an op's production kernel changes inside your distribution's support, split the
definition before measuring, not after.

## What you are given

| what | value / where | notes |
|---|---|---|
| `$MODEL_DIR` | the new model's checkpoint | read `config.json` first: layer kinds, attention type, MoE (experts, top-k, shared), MTP head, quantization |
| `$IMAGE` | the serving image | the workset is specific to it: tag every definition with the framework version and re-read the dispatch per image |
| a kernel profile and a live deployment to match | from the requester (named in the goal or placed in your workspace): ideally a `kernel_profile` handoff of the `kernel_profiling` package plus the decode log / server-info of the deployment being optimized | if neither exists, take one with the `kernel_profiling` method (`handoff:kernel-profiling-overview`) and a decode bench (`decode_bench_tool_build`, `handoff:decode-bench-tools-overview`); say in the README which you used |
| examples | `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`) | `handoff:workset-glm52-decode` = `assets/examples/workset-glm52-decode/`: the recipe (README `## How to run`), the generator, analyzer, live-batch helper and oracle fix in `items/codes/`, `items/command` |
| other kernel handoffs | `handoff:<id>` not shipped here | available through the canonical Wiki handoffs and shipped as examples of the sibling packages (`decode_bench_tool_build`, `kernel_profiling`, `kf_kernel_optimization`, `gemm_retune`) |
| Wiki serving evidence | in the Infera source checkout that exported this package, resolve `handoff:<id>` at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` | Step attribution, non-kernel limitations, simulated-acceptance and overlay evidence. [decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md), [custom-ar-garble](../../../../handoffs/glm-5-2/custom-ar-garble/README.md), [kernels](../../../../handoffs/glm-5-2/kernels/README.md), [sim-acceptance-waiver](../../../../handoffs/glm-5-2/sim-acceptance-waiver/README.md), [kf-decode-overlay](../../../../handoffs/glm-5-2/kf-decode-overlay/README.md), [kf-campaign-fused-indexer](../../../../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md). |
| your space | `$AGENT_SYS_MY_WORKSPACE` (`${WORK}`), `$AGENT_SYS_MY_LOGS` | profiles, analysis JSON, dataset, scratch |
| your output | `$AGENT_SYS_OUTPUT_OPERATOR_WORKSET` | one content dir: `README.md` + `items/` |
| GPUs | none reserved by this task | machines are shared: use only GPUs you checked idle (no process, ~0 % use, VRAM free) and say which |

## Success, stated so it can fail

All of these, in the workset (bar proposed; the requester gave no number for a new model):

1. **Live distribution, measured**: the batch (and, for context-dependent ops, context) distribution behind the shape
   probabilities is measured at the target concurrency on the deployment being optimized (log window, sample count,
   histogram), with the padding/graph-snap rule that turns it into kernel row counts read from code. An assumed
   distribution fails this item unless the README says why no live run was possible and labels every probability
   "assumed".
2. **Coverage and the remainder named**: the exported definitions' weighted share of attributed iteration kernel time
   is stated (GLM-5.2: 75.1 %), and everything else is listed with its share: communication, glue, small ops. A
   remainder above ~25 % without a row-by-row account fails.
3. **Shares at the support points**: each scored shape bucket is backed by a measured point at that batch size (not
   extrapolated from one batch size), with graph replay verified on that point.
4. **Reference == production, shown**: for every definition you recommend for optimization, its reference was
   compared with the production kernel of `$IMAGE` on real (or production-distributed) tensors, with the measured
   agreement (bitwise, SNR dB, set equality) and the tolerance derived from it. A reference that only "executes" fails.
5. **Reproducible from the handoff**: `items/codes/` holds (or points to, with commit and paths) the extraction and
   generation code and a command sequence that regenerates the workset from the profile and the live log.

## STEPS

0. **Preflight and intake.** Read `$MODEL_DIR/config.json` and write the model's op inventory (attention type, MoE,
   MTP, quantized linears, norms) into `${WORK}/intake.md`. Locate the profile and the live deployment. If you will
   run GPU work: check the GPUs are idle and the image is present; budget ~10-16 min per measured point (first-point
   graph capture took 260-271 s vs ~11 s warm on GLM-5.2; a TP0/TP3 weight-load straggler ~2x). Step 5 needs a decode
   bench: a `decode_bench_tool` handoff from the requester, or the public Wiki example at
   `$INFERA_REPO/agent_sys/inference_wiki/tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench`.
   **Accept when:** intake lists every op class with its tag ([agnostic] / [arch:...]) and you know which profile and
   which live log you will use; if step 5 is needed and no bench is reachable, report it and stop (or run the
   `decode_bench_tool_build` package first).

1. **Pin the deployment** from the running server's resolved arguments (`/get_server_info` or `/server_info`,
   depending on the SGLang version), not the launch line: parallel layout (TP / attention-DP / EP / DCP), speculative
   config, KV dtype and page size, attention and indexer backends, captured graph batch list, `max_total_num_tokens`,
   custom all-reduce on/off. **Accept when:** `${WORK}/deployment.json` holds them and every later tag comes from it.

2. **Write the iteration structure**: which forwards one decode step pays and in which mode, calls per iteration per
   op. GLM-5.2 (EAGLE 5/6/1): draft DECODE x4 (1 token/request) -> TARGET_VERIFY (6 tokens/request) ->
   DRAFT_EXTEND (6 tokens/request); MoE in 75 of 78 layers, indexer on 21. Without MTP the structure collapses to one
   decode forward with rows = batch. **Accept when:** a table of (phase, op, calls/iteration, rows as a function of
   per-rank batch B) with the code location that justifies each row formula.

3. **Measure the live batch distribution** (the step GLM-5.2 skipped). Histogram per-rank running requests from the
   decode log or `/metrics` over a steady window at the target concurrency (`items/codes/live_batch_hist.py` of the
   example: written afterwards and never run on GLM-5.2, so first check its log regex against your engine's decode
   log lines and that it sees one line per DP rank), then map to kernel rows: the padding rule (GLM-5.2 DPA: bs_graph = snap_up(max over DP ranks of B) to the
   captured list) and the per-phase row formulas of step 2 (GLM-5.2: verify/extend T = 6 bs_graph, MoE rows G = 4 T
   after the DP all-gather). Re-derive after any stack change that moves B or rows per request (MTP depth, decode
   mem fraction, max-running, admission policy). For context-dependent ops, take the context distribution from the
   same window and keep the source log with the workset. **Accept when:** histogram (samples, window, mean, mass at
   each bucket), the derived row-count distribution per op, and the 2-4 support points that carry most of the mass.

4. **Map kernels per row range from code** (Analysis section): for each op and each support point, the production
   kernel that runs, and every threshold inside the support where it switches. **Accept when:** a table (op, row
   range, mode, kernel, file:line); a definition boundary wherever the kernel changes.

5. **Measure each support point** with the decode bench (GLM-5.2: the in-process step bench,
   `handoff:tool-inprocess-step-bench`): a graph-ON profiler window for time and an eager window in the same run for
   launching op + input dims, optional shape capture and per-call device timers. Gate every point on the graph
   replay counters (GLM-5.2: target = draft = draft_extend = 34 of 36 iterations), not on the flag: an unmodified
   bench captured graphs and never replayed them. Repeat one point to see the noise (GLM-5.2: t_iter 0.3 %, but
   communication 10.0 vs 11.0 ms). Shipped code: shape capture is in `handoff:profile-decode-side-prefill-shapes`
   items/code (applied on top of the bench copy); the in-run eager window and per-call device-timer samples were
   never shipped, so take the eager twin from a separate `--disable-cuda-graph --profile` run at the same
   (B, context) and smoke one point first. **Accept when:** each point has its trace pair, a verified replay count and
   t_iter; one repeat pair is recorded.

6. **Attribute kernels to definitions** (`analyze_sweep.py` pattern: classify eager kernels by launching op + dims,
   split graph-ON time by eager proportions, scale invisible graph phases by device timers). Rewrite the
   classification rules for your model; audit the "other GEMM", "glue" and unclassified rows by kernel name each time.
   Weighted value = sum over support points of P(point) x value(point). **Accept when:** a per-op x per-point table in
   us/iteration with the weighted share, the exported coverage, and the non-kernel rows (communication, glue) named.

7. **Pick and rank operators.** Rank by weighted share at the LIVE distribution x plausible speedup against the e2e
   noise band of the deployment (~3 % run/node spread on GLM-5.2 PD AgentX). An op whose best-case saving stays under
   the band will not show end to end (the GLM-5.2 fused indexer: picked by step-count share, ~0.57 ms of ~40 ms, no
   measurable e2e change). Communication and glue are levers too, not kernels: name them for the PD campaign (custom
   all-reduce, fusion, layout) instead of a definition. **Accept when:** a ranked list with share, expected saving in
   ms/iteration and % of TPOT, and the reason per op (kernel campaign, GEMM retune via `gemm_retune`, non-kernel lever,
   or skip).

8. **Generate the workset**: per selected op a definition (axes const/var, dtypes, inputs/outputs, a torch
   reference), workloads at the support shapes with their probability and calls/iteration, and blobs for every
   value-sensitive input (indices that drive gathers, sequence lengths and block tables, MoE routing ids/weights,
   quantization scales: random int8 exponents give NaN / huge values). The GLM-5.2 example used the FlashInfer-Trace
   (flashinfer-bench) layout via a deterministic stdlib generator; KernelForge does not read it, so also state per op
   what a KF task needs: the production kernel file and function, scored vs unscored cases with their weights, the
   per-call in-model time anchor (verify-phase time / calls per iteration). The harness times the op the way the
   model calls it: graph replay, and a working set rotated past the last-level cache (GLM-5.2 rotated 4-8 KV pools or
   weight sets to exceed the 256 MB MALL). **Accept when:** regeneration is deterministic (hash list matches) and every
   reference executes on every workload.

9. **Prove reference == production, then set tolerances.** On real or production-distributed tensors, compare each
   reference with the image's production kernel (a pristine copy proven equal to the image's kernel first). Write the
   reference from the production numerics (quantizer rule, rounding, accumulation order where it matters), not from a
   paper. Then calibrate the gate: measure where production itself scores against your fp32 reference and set the
   gate below that, and for selection ops (top-k, index sets) gate on scores or set equality, calibrated by
   perturbation, not on output SNR. **Accept when:** a table (op, comparison method, measured agreement, gate,
   production vs gate) for every recommended op; disagreements are fixed in the reference or explained.

10. **Write the handoff** (below), optionally run the quick self-check, stop anything you started. Meeting "What is
    checked" is the whole bar; spend the remaining effort on the live distribution, the reference proofs and the
    open directions, not on polishing the write-up.
    **Accept when:** the checks of "What is checked" pass and every container you started is stopped.

## Step back when progress stalls

If attribution will not converge (a large unclassified share after two rounds of rules, points that disagree beyond
the repeat noise, a reference that will not match production after two fixes), stop refining that piece and change
the angle: take the shape set from a different source (the AKLR export path of `handoff:tool-perop-microbench`
records every call reaching its entry points — exact shapes, but Python-dispatch counts, never time weights), profile
the live server instead of the bench (`handoff:profile-e2e-live-server`), capture real routing / indices from a
server dump with graphs off, or ship the op with its open question labelled and move on to the next ranked op. Also
re-check after every ~3 support points whether the ranking from step 7 still holds; a ranking change matters more
than another decimal of share.

## Traps (each one cost time on GLM-5.2)

- **The batch model was an assumption, and wrong.** Assumed N(9, 5/3) per rank -> bs_graph 10/12 carried 91 % of the
  mass and were the only scored cases; live was 4.6-5.4 per rank, bs <= 8 in 88-93 %. Even with padding to the DP
  max, 61-75 % of the mass sat at bs_graph <= 8, outside every scored case (`handoff:workset-glm52-decode` Result 3).
- **"Reference executes" is not "reference is right".** The MoE reference ran on 80/80 workloads and scored
  13.0 / 12.8 dB against production; the production activation quant was `2^ceil(log2(amax/6))` + round-to-nearest-even,
  bit-exact once fixed (`handoff:kf-campaign-moe-mxfp4`).
- **Gates need calibration against production.** The production sparse-MLA split-K path scored only 26.5-27 dB vs
  fp32 at small batch (a 30 dB gate would reject production; 25 dB used); a 30 dB gate on the indexer admitted
  selections with recall ~0.85 (60 dB on scores used) (`handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-indexer`).
- **Shares do not carry across batch sizes.** Indexer 5.1 % at bs 4 -> 12.4 % weighted over bs 8-14; o_proj 9.1 % ->
  6.8 % (`handoff:profile-decode-side-prefill-shapes`). Measure at the support points.
- **The kernel changes with rows, mode and image.** Rows <= 48 went to a fused indexer on later images, so the paged
  definition missed the dominant live path; DCP layouts use different sparse / indexer kernels; a later image routed
  shapes elsewhere. Tag layout and framework; re-read the dispatch per image (`handoff:kf-campaign-fused-indexer`).
- **Communication is a top item and not a kernel** (13.7 % at bs 4, 17.1 % weighted, with custom all-reduce off).
  State it so nobody expects a kernel campaign to recover it ([decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md), [custom-ar-garble](../../../../handoffs/glm-5-2/custom-ar-garble/README.md)).
- **Graph-ON traces can miss whole graphs** (the draft-decode graph launched with 0 correlated kernels); that phase
  was device-timer scaled and the noisiest. A profiled run is not a latency or score number ([kernels](../../../../handoffs/glm-5-2/kernels/README.md)).
- **Labels and name rules mislead.** The analyzer called the target lm_head "draft lm_head" in verify; a teammate saw
  regex bucketing put a top-k kernel under MoE. Audit by kernel name.
- **The driver's per-call time can disagree with the model.** Sparse MLA matched the in-model anchor (~89 / 114 us);
  the MoE driver ran ~0.235 ms vs 0.188-0.199 ms in model, never explained. Record the anchor per op so the consumer
  sees the gap.
- **Synthetic inputs hide value-dependent behaviour**: uniform routing hides expert imbalance; random indices hid a
  selector-cap overflow found only by replaying 24 real captured calls (4/24 ran at 0.20-0.28x; real contexts reached
  ~690k tokens vs the synthetic lognormal's p90 283k) .
- **Simulated acceptance** makes TPOT a speed number only; never present it as correctness ([sim-acceptance-waiver](../../../../handoffs/glm-5-2/sim-acceptance-waiver/README.md)).

**Additional historical DSv4.1-Flash observations from proposed knowledge changes.**

- **The timed region must be the kernel, not the harness.** (DSv4.1-Flash mHC seam, 2026-11-24.) The harness compares
  one tensor, so `run()` packed the seam's outputs with a `torch.cat`; that copy sat inside the timed region and cost
  more than the Mega-MHC kernel itself. Forge found it at once: every "2-4x" KEEP removed the harness copy (the kernel
  was untouched, code-read of each diff), a gain vLLM can never see. Make the baseline's packing zero-copy (kernel writes
  into the packed buffer, one small tail launch), then time the bare baseline against the kernel's in-model per-call
  anchor before any campaign: the two must agree (here 0.35 ms vs ~0.4 ms in model only after the fix).

## What to write

Into `$AGENT_SYS_OUTPUT_OPERATOR_WORKSET` (content type `code`). The layout below is what the consumer looks for;
only the parts named in "What is checked" are enforced, the rest is guidance: fill what you measured, say what you
did not.

    README.md            ## Purpose    what the workset is for, model + layout + image it matches, the takeaway
                                       (top ops, coverage, live distribution) in one paragraph, transferability tags
                         ## Interface  dataset layout; per definition: axes, dtypes, inputs/outputs, tags (layout,
                                       framework, phase); the blobs and why each cannot be random; the scripts with
                                       their CLI; what a KF task needs per op (kernel file/function, scored cases and
                                       weights, per-call anchor)
                         ## Boundary   covered vs not covered (layouts, phases, share not exported, references not
                                       checked against production, assumed vs measured distributions)
                         recommended:  ## How to run (the steps with commands), ## Result (live histogram, per-op x
                                       per-point table, weighted shares and coverage, reference-vs-production table,
                                       ranked list), ## Environment, ## Watch out, ## Open directions (what was not
                                       measured, flip conditions, the cheap analysis before a GPU run), ## Related
    items/codes/         the extraction and generation code (desensitized copies; paths -> env vars or arguments)
                         and example definition / workload / meta files, or POINTER.md (repo, commit, paths) plus
                         the key files; no file > 1 MB, no data dumps (large blobs: generator + hash)
    items/result/        recommended: summary.json (keys below), per-op x per-point CSV, live_batch.json
    items/command        recommended: bash with the command sequence, placeholders `${MODEL_DIR}` `${IMAGE}` `${WORK}`

`items/result/summary.json` (recommended; nothing in it is enforced by this task's check):

| key | content |
|---|---|
| `status` | `kept` (ready for a campaign), `open` (shapes measured, references not yet proven), `info`, `void` |
| `model`, `layout`, `framework` | what the workset matches |
| `live_batch` | {source window, samples, mean per rank, mass per bucket} or `"assumed"` with the reason |
| `coverage_pct` | weighted share of attributed iteration kernel time covered by the definitions |
| `non_kernel` | {communication_pct, glue_pct, ...} |
| `ranked_ops` | list of {op, share_pct, expected_saving_ms, route: kf / gemm_retune / non-kernel / skip} |
| `reference_vs_production` | per op {method, agreement, gate} |

## What is checked

The checks are a minimum bar, kept light on purpose: they catch a handoff nobody can use, nothing more. Passing them
says nothing about whether the shapes or shares are right; that part is on you. Polishing wording, line counts or
optional keys to look complete is a waste of time better spent on the live distribution or a reference proof.

- `check_operator_workset`: no template text in prose (an unfilled fill-in marker is a problem; one quoted in
  backticks or a code fence is a mention) and no literal secret values in any file (archives are scanned
  decompressed).
- agent_sys itself (the handoff store) wants the three README sections Purpose / Interface / Boundary, each with
  prose directly under its `##` heading (a section holding only `###` subheadings counts as empty), and a non-empty
  `items/codes/`.
- Optional quick self-check: in a scratch dir under `${WORK}`, `cd` there, write `inputs.json` =
  `["operator_workset"]`, `materials.json` = `{"operator_workset": "<output dir>"}` and `args.json` =
  `{"forbid_placeholders": true, "forbid_secrets": true, "require_items": ["codes"]}`, run
  `python3 $AGENT_SYS_TASK_PACKAGE/assets/lib/handoff_check.py` and read `validator_report.txt` (only PROBLEM lines
  matter).

## Hard limits (safety and correctness)

These protect other people's work, shared hardware and the truth of the result; everything else in this brief is
guidance.

- Delete nothing outside `${WORK}`; no recursive delete with a variable target; named paths only.
- Touch only containers you started (own name prefix; `docker stop` only, logs saved first) and only GPUs you
  checked idle: the machines are shared.
- Never present an assumed distribution as measured, a profiled time as a latency, or simulated-acceptance numbers as
  correct output; label each.
- No secret values, other people's names, internal host names, cluster names, user paths or internal registries in
  the handoff; paths are `${WORK}` / `${MODEL_DIR}`, the image `${IMAGE}` plus upstream component commits.
- Leave the examples and the task package unchanged.

## Guidance

- Analysis first (code via LSP / serena, upstream issues / PRs, the logs and traces you have); a GPU point when it
  measures what the analysis cannot settle.
- Time weights from graph-ON profiles, shapes from an eager twin in the same run, probabilities from the live
  distribution.
- One definition per production kernel path; split at row / mode thresholds.
- When a piece stalls, change the angle (step back section) instead of refining the same rule set.
- The GLM-5.2 numbers are priors; a new model's top ops, shares and thresholds will differ.

Historical examples retain repository-relative source locators, including original author directories and script names. For new Handoffs use role names, portable paths and neutral filenames.
