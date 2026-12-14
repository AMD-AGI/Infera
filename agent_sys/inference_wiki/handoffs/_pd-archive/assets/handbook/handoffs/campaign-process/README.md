# Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream

## Purpose

What this node is: the way a multi-week PD-disaggregated tuning campaign was run, independent of any single lever.
It covers five inline sub-items: a ranked idea ledger kept current (`idea-ranking-ledger`), research verified
adversarially before it drives GPU time (`research-adversarial-verify`), an explicit debug loop for bring-up, crash and
regression (`debug-loop`), running the work with supervised agent teams and scripted round guards (`agent-team-ops`),
and reproducible pack-ups plus upstream PRs (`packup-upstream`).

Transferability: **[agnostic]**. Nothing here depends on GLM-5.2, MI355X, SGLang or Mooncake; the examples do. It applies
to any campaign where one benchmark run is expensive (a 1 h closed-loop AgentX run per point on two 8-GPU nodes), the
bottleneck moves as the stack improves, many external recipes are available, and failures (memory-access faults,
garbled output, hangs) are rare and costly to reproduce.

Context: the GLM-5.2 campaign went from 20,711 tok/s/chip (C40, 2026-09-18) to a mean of 3 runs of 48,204 tok/s/chip
(C104, 2026-10-28), all with simulated MTP acceptance. That trajectory is the sum of many levers (see the sibling
handoffs); this node does not claim any part of it. What it records is how the work was organised, which process
choices demonstrably saved or wasted runs, and the traps.

Takeaway for a new model:
1. Keep ONE master ledger, one row per optimization: source tag, run id, result vs its parent, status
   (KEPT / NEUTRAL-KEPT / REJECTED / FAILED / N/A / TODO / OPEN / NO with a reason). Import external recipes as a ranked
   hypothesis list scored against YOUR measured bottleneck, then run them one variable at a time. On GLM-5.2 most
   imported knobs did not transfer (our count over the Result table: 10 of 14 runs sourced from external recipes or the
   teammate kit were rejected, neutral or failed),
   and 3 of 4 numerics deltas of a peer's known-good kit were no-ops on our image (shown by greps, not runs).
2. Before a research claim drives a run, have an independent verifier re-derive it from raw data. Verifications here
   refuted decision-relevant claims (a "best TTFT" that was not, a "cap rarely hit" that bound on one DP rank) and
   re-ordered the lever plan. Label every claim measured / inferred / unknown; a code-read inference still needs a
   cheap startup check (one inferred "passes" validation killed the first launch).
3. Debug non-trivial failures in a loop with a written pass/fail target, one change per pass, several evidence
   sources and a known-good reference to diff against whenever one exists. A single surviving config difference is a candidate,
   not a cause.
4. Script every round end to end (disk check -> launch -> wait for the first benchmark arm -> stop -> verify both nodes
   are clean), add a liveness guard, and supervise agents with a poll rule (record a first sighting, intervene on the
   second).
5. Pack every milestone so a stranger can reproduce it, verify the pack by a cold read (sha256, re-derived numbers),
   and upstream fixes only with isolated evidence after a duplicate search. Stack throughput measured with simulated
   acceptance is never patch evidence.

## Tree position

- Parent handoff: `methodology` - Methodology: tuning flow, measurement discipline, bottleneck localization (area node).
- Ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree.
- Child handoffs: none (leaf handoff).
- Sub-items covered inline (section "Sub-items" below):
  - `idea-ranking-ledger` - Rank imported ideas against the measured limiter; keep a master ledger.
  - `research-adversarial-verify` - Research workflows with adversarial verification before GPU time.
  - `debug-loop` - Debug loop for bring-up, crash and regression.
  - `agent-team-ops` - Running the campaign with agent teams.
  - `packup-upstream` - Pack-up, desensitization and upstreaming.
- Cross-links (edges from tree.final.json):
  - `used-by -> tuning-flow` (the ordered tuning flow runs on this process: ledger, one variable per run, pack-ups).
  - `related -> measurement-discipline` (is a delta real: noise band, replicate, live config).
  - from `debug-loop`: `skill -> iterative-debug-loop`, `uses -> gpu-fault-localization`, `uses -> garble-bisect-method`.
  - from `packup-upstream`: `skill -> experiment-result-packup`, `skill -> open-source-pr`.

## How to run

The commands are in `items/command` (subcommands `ledger-row`, `knob-applied`, `peer-delta-defaults`, `round`,
`guard`, `queue`, `packup-verify`, `upstream-dupe-search`, `dco-check`). The steps below are a suggested order and a
minimum bar, not a checklist to polish: a ledger row or a pack-up that a stranger can follow is enough; time spent on
formatting trivia is better spent on analysis or an exploratory run. The hard lines are safety (clean stop, never touch
other people's containers or files) and correctness (simulated acceptance is not correctness; verify a knob was live).

0. Analyse before a costly run. For any lever that needs a 1 h slot, first spend the cheap analysis listed in
   "Open directions" below: read the code path that consumes the knob (LSP / serena on the engine source), search
   upstream issues/PRs, and read the existing trace / log / stage metric. Run the experiment only when it can
   discriminate between named hypotheses; skip it when the analysis already settles the question.
1. Ledger. Keep one master ledger (on GLM-5.2: sections A applied/measured in run order; B external idea list items not
   yet in A, with status and reason; C, D other candidate lists; E schedule; F next plan). A header with the goal
   (here: throughput only, latency not a constraint), the score definition, the noise band, and the status vocabulary
   helps. Tagging each row's source ([OWN] own idea, [TM] teammate kit, [IX] InferenceX, [ATOM], [R] external report
   item P<n>, [PR] PR analysis item) is what made the transfer count below possible.
2. Rank imported ideas. Write the measured facts the ranking leans on (on GLM-5.2: decode KV usage and the fraction of
   time >= 0.95, decode step and verify time, prefill PP stage busy fraction and gaps, RDMA share of line rate). Score
   each candidate by probability of gain x size ON THESE FACTS, not by its published gain on another platform. Write
   the order and the confirming measurement of each item into a plan file.
3. Before each external knob: check it is not a no-op on your image (grep the default and the reader:
   `peer-delta-defaults`). Before trusting a past result: check the knob was live in that run's server log, not in the
   recipe text (`knob-applied`).
4. Research gate. For any plan built on analysis (log statistics, code reads, other teams' reports): parallel readers
   (code + data) -> synthesis -> an adversarial verifier re-deriving each decision-relevant claim from raw data -> a
   completeness critic (what was missed, which "nothing exists" claims are fragile, did a "success" run actually
   benchmark). Prefer verifier-confirmed claims for the plan; scale the gate to the cost of the decision (a one-line
   grep needs no workflow). Write predictions and falsification criteria before the run. Validate code-read
   inferences with a dry startup before a 1 h slot.
5. Run rounds one variable at a time vs the current best, through a scripted orchestrator (`round`) with a liveness
   guard (`guard`) and a queue so the nodes are never idle (`queue`). Judge by qps, ISL, TTFT/TPOT and stage
   histograms with the score, against the replicate noise band (sibling `measurement-discipline`).
6. When a run crashes, garbles or regresses: switch to the debug loop (sub-item `debug-loop`): written target, a
   known-good reference, one change per pass, each expensive run designed to split several hypotheses.
7. After each milestone: pack up (seven essentials), cold-read verify (`packup-verify`), update the ledger and the
   upstream status table. Upstream only with isolated evidence after `upstream-dupe-search`; sign off (`dco-check`).

Decision rules: an item is KEPT only if it beats the replicate spread of the reference (on GLM-5.2: +-0.9 % at C80,
+-1 % at C104, 3 runs each) or is replicated; inside the spread it is NEUTRAL (keep only if it removes a known
deficiency, e.g. untuned GEMM shapes); a rejected item is re-opened only when the stack changed the fact that made it
fail (record that fact in the row). When about three consecutive kept-or-neutral one-knob runs each gain less than
~2x the noise band (GLM-5.2: < ~2 %), and every ~5 scored runs regardless, stop adding knobs and re-diagnose the binding stage (see "Open directions"); keep some budget for exploratory runs. GLM-5.2
numbers here are priors, not rules.

## Result

What the process produced on GLM-5.2 (2026-09-18 .. 2026-10-28). Labels: llr<n> = run n of the 4+4 reproduce-and-tune
series (PP4xTP1 prefill -> TP4/DP4 DPA decode, cross-node); llr7 = 41,679 reference for the ranked plan; llr37 = best
stack (C104, mean of 3 = 48,204). Scores = AgentX tok/s/chip, 3600 s, simulated MTP acceptance (3.61 at K5, 2.99 at K3).
Noise band: +-0.9 % at C80 (3 runs each of two configs), +-1 % at C104 (3 runs). Single runs unless noted.

Ranked plan from the external-recipe review (28 candidates P1-P28, none measured on our stack), outcome per item:

| rank / id | change (one variable) | run | result vs reference | date | status | evidence |
|---|---|---|---|---|---|---|
| 1 / A1 | decode graph capture set, 11 sizes, max 96 (per-rank cap stays 64) | llr9c | 37,990 vs llr7 41,679 (-8.9 %, padding) | 2026-10-24/25 | rejected | experiment |
| 2 / A2 | decode mem 0.95 (with custom AR + kernel-team decode kernels) | llr8 | HSA out of resources | 2026-10-24/25 | void (failed) | experiment |
| 2 / A2 | decode mem 0.93 | llr10 | 41,453 (neutral, TTFT p90 -8 %); crashed once at heavier load (llr17) | 2026-10-24/25 | neutral-kept | experiment |
| 3 / C | prefill `--pp-async-batch-depth 1` | llr11 | 42,506 (+2.5 %) | 2026-10-24/25 | kept | experiment |
| C follow-up | prefill `SGLANG_PP_COMM_OVERLAP=1` | llr21/21r/22 | mean 43,399 (+1.7 % vs llr14 config mean 42,689) | 2026-10-24/25 | kept (later: garble contributor, second-hand) | experiment, 3 runs |
| 4 / B | decode radix cache + router session-affinity both | llr12 | 40,814 (-4.0 %, DP-rank imbalance) | 2026-10-24/25 | rejected | experiment |
| 5 / D | decode `--stream-interval 30` | llr13 | 42,892 (+0.9 %) | 2026-10-24/25 | neutral-kept | experiment |
| 6 / E | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | llr14 | 43,043 (+0.35 %); config mean 42,689 (3 runs) | 2026-10-24/25 | neutral-kept | experiment |
| 7 / F | verify-graph kernel breakdown | llr18 / llr19 | eager start-up crash / `rocprofv3 --attach` wrote no output | 2026-10-24/25 | void (failed) | experiment |
| - | prefill HiCache io direct (external P7) | llr16 | prefill 0.21 batch/s, stopped | 2026-10-24/25 | rejected | experiment |
| 8 / G | MTP K3 (EAGLE 3/1/4, sim 2.99) (external P10) | llr27 | 46,565 (+4.8 % vs llr24 44,432) | 2026-10-26 | kept | experiment |
| 8 / G | INT4 quick reduce (external P9) | llr50 | 48,010 (-0.4 % vs C104 mean 48,204) | 2026-10-27/28 | neutral | experiment |
| - | draft experts online FP8 (external PR item 9, FP8 variant) | llr26 | 45,066 (+1.4 % vs llr24) | 2026-10-26 | kept | experiment |
| - | MLA bmm per-M configs (external P15 / PR item 5) | llr28 | 44,847 (+0.9 % vs llr24, inside spread) | 2026-10-26 | neutral | experiment |
| - | decode `--enable-dp-lm-head` (external P8) | llr40 | 46,898 (-3.1 % vs C104 mean 48,408 of 2) | 2026-10-27 | rejected | experiment |
| - | concurrency up (external P13): C88, C96, C104 | llr23 / llr24 / llr37 | 44,233 (+1.9 % vs C80) / 44,432 (+0.45 % vs C88) / 48,713 (+1.7 % vs the later C96 stack mean 47,897; llr37 is on the llr35 stack, not llr24's) | 2026-10-25..27 | kept | experiment |

Count (our own count over the table above: ledger runs whose source tag is an external recipe / report / teammate kit,
excluding concurrency, the own item F, the user-requested variants llr25 / llr31 / llr34 of PR items, which were
failed / neutral / neutral, and the own-patch variants llr51 (decode mem 0.96, "P25-adjacent", unreplicated +1.2 %) and
llr52 (own patch for external P18, neutral); llr11 and llr21 are counted although the ledger tags them teammate-kit /
own code read with an external-report equivalent): 14 runs; kept 4 (pp-async-batch-depth, PP comm overlap, K3, draft FP8), neutral 5 (decode mem 0.93,
stream-interval, CLIP 8, INT4 quick reduce, MLA bmm configs), rejected 4 (graph capture set, radix + affinity, HiCache
direct, dp-lm-head), failed 1 (decode mem 0.95 at llr8; the same knob became a +1.1 % win later, llr33 = llr32 + mem 0.95,
on the K3 + draft FP8 + tuned BF16 GEMM csv stack). The count is sensitive to these tagging choices; read it as
"most", not as a rate. First ranked round (10-24/25): C (+2.5 %) and its follow-up PP comm
overlap (+1.7 %) were the only clear wins; mean 41,679 -> 43,399 (+4.1 %). The PP comm overlap later proved a main
contributor to garbled output under real acceptance (teammate bisect, second-hand); removing it cost -14.4 % at C104
(llr44 41,457 vs 48,408) - a kept lever can carry a correctness debt the simulated-acceptance score cannot see.

Other process outcomes:

| sub-item | what happened | numbers | date | evidence |
|---|---|---|---|---|
| idea-ranking-ledger | peer known-good kit's 4 numerics deltas checked by grep in our image | 3 of 4 no-ops (default already equal / string absent); surviving row = the answer; 4 greps replaced 3 launches | 2026-09-18 | code-read |
| idea-ranking-ledger | external items explicitly NOT run with a reason (N/A for the shape, cap never binds, no events in router logs, no-op in image, topology fixed by the user, stability-only) | P6b, P11/P14/P16/P19-P24/P27 (DCP-only), P28, PR items 12/13/19 | 2026-10-26..28 | code-read / log read |
| research-adversarial-verify | verify pass over capacity research | refuted "run e2f has the best C40 TTFT" (lever #1 evidence; e2f, e1c = runs of the v0.5.21 bring-up; e1c 5.14 s < e2f 5.57 s); refuted "running cap hit < 0.1 %" (DP3 0.70 % of samples, decode queue 1-5); graph ladder "up to 64" clipped to 16; plan v2 made max_running 96 a primary lever | 2026-10-12 | experiment (log/JSON re-derivation) |
| research-adversarial-verify | 3 analysts + synthesis + 2 adversarial reviewers + adjudicator on the C40 ceiling | only findings reproduced by both reviewers kept (decode-bound; matched-load penalty in 5/7 windows incl. runs without the suspected change) | 2026-10-11 | experiment |
| research-adversarial-verify | research marked a startup validation "passes [inferred]" | first launch died at startup (attention-DP width read before an earlier rewrite); fixed by a one-line patch next round | 2026-10-13 | experiment |
| research-adversarial-verify | completeness critic over 5 DCP research reports | "no NVIDIA GLM-5.2 DCP number" was incomplete (4 more PRs with numbers); a "success" sweep run had all benchmarks skipped | 2026-10-21 | second-hand sources, critic read |
| debug-loop | garbled-decode root cause, single-variable rounds R01-R07 with a known-bad reference | root cause in the five rounds R03-R07 (R01 probe from an earlier workspace, R02 aborted), run 09:05-10:00 UTC per the pack-up README | 2026-09-18 | experiment |
| debug-loop | memory-access-fault elimination | not one GPU (faults on GPU 3,5,3,4), not OOM (fault at token usage 0.03-0.66), not custom AR / image layer / env drift / idle time; 21-agent audit: 0 config differences between the clean C40 and faulting runs -> clean run = lucky survivor | 2026-09-19 | experiment |
| debug-loop | retro over earlier pack-ups | a knob (CHUNK_GB=512) present in recipe text had 0 matches in the proven run's log: the launcher never read that EXTRA_ENV; the hypothesis it addressed stayed latent | 2026-10-10 | experiment (log grep) |
| agent-team-ops | liveness guard v1 armed at launch | stopped run llr9b during warm-up by mistake (decode logs no batch lines for ~19 min of warm-up); v2 arms only after the profiling phase starts | 2026-10-24 | experiment |
| packup-upstream | upstream filing round | 11 owned core PRs (5 ready for review, 6 draft) + 2 issues; 7 local patch families found already covered upstream (duplicate closed, evidence contributed) | 2026-10-27/28 | official-source (GitHub state) |
| packup-upstream | cold-read verification of pack-ups | scores re-read from source JSONs match results.csv; scripts sha256-identical to originals; missing helper scripts added | 2026-10-14 | experiment |

## Environment

Placeholder environment (details in `items/env/environment.md`):
- Two 8-GPU AMD MI355X nodes, `<prefill-node>` -> `<decode-node>`, KV over Mooncake RDMA; four GPUs per leg on the
  best stack. A shared NFS for kits and logs (`${WORK}`), a local disk per node for run outputs.
- `${IMAGE}` (SGLang v0.5.21/v0.5.22-based ROCm image + local patches). Upstream versions as written in the sources:
  sglang 0.5.19.dev20260917+ga9fb1c3238 (September rounds), v0.5.21 / v0.5.22 bases (October); upstream PR bases
  sglang 8a455f1b9005a05091ad1825f0f3493bfd74d27d, Mooncake 81b3694b1bcde8af454457f835734f1306420fb3.
- Agent tooling: Claude Code agent teams and Workflow scripts (leader + workers + verifiers), Bash tool (sleeps capped
  at 10 min), `gh` CLI, agent_sys skills of Infera PR #208 (head 50440c46, OPEN) with the `astk` CLI.
- Workload: AgentX (InferenceX agentic-coding replay) closed loop, 3600 s, warm-up 10 requests per lane.

## Watch out

- Simulated MTP acceptance waives correctness. Every throughput number above was measured with
  `SGLANG_SIMULATE_ACC_LEN`; the best stack garbles under real acceptance (teammate bisect naming PP comm overlap and
  decode custom AR, second-hand; our own single-server probe also gave garbage with the kit's decode fusion flags plus
  custom AR, flag not isolated). A ledger KEPT under simulation is "kept for throughput", not "safe".
- Comparability: a "proven" run with REAL acceptance and later runs with simulated acceptance (and a different decode
  mem) were once compared as if equal; record the acceptance mode and memory fraction in every ledger row.
- Ranking is judgment. The probability x size order is not a measurement; record it as a plan and let the runs decide.
  Sensitivity models (e.g. chunk-overhead fraction) are bands, never results.
- External numbers (ATOM ~48K, Dynamo+SGLang ~55-64K on GB300; other engine and/or hardware) are second-hand leads,
  not targets.
- A rejected item can become a win after the stack changes (decode mem 0.95: failed at llr8, +1.1 % at llr33 after K3,
  draft FP8 and the tuned GEMM csv; that freed memory is the reason is an inference, mechanism not established). Record the blocking fact in the row.
- Verify that a knob was live (server log / server_args dump), not that it is in the recipe or the site file. A generic
  EXTRA_ENV the launcher never reads is a silent no-op; so is a patch whose target module does not exist in the image
  (a fused-indexer overlay was a no-op for this reason: 0 log lines in llr22).
- Research claims: "nothing exists" and "passes [inferred]" are the most fragile. A run can still expose a bug the
  research missed.
- Debug: a single surviving difference is a candidate, not a cause (custom AR then the image layer were each blamed and
  refuted). Resolve config values to runtime meaning (an empty model override means the model default applies). The last
  logged batch before an async abort is not proof of the crashing input. State the window of any maximum.
- Agent teams: teammates in long blocking sleeps miss messages (keep waits <= 5 min); status messages can be minutes
  stale (put a timestamp in the body); briefs must state writable files, the escalation path and the delete rules;
  subagents leave helper files outside the sanctioned workspace (audit after each workflow; do not delete what is not
  yours).
- Upstream: stack throughput is not patch evidence; skipped CI jobs (maintainer label gate) are not passes; some
  upstreams require human line-by-line review of AI-assisted changes; a force-pushed closed PR cannot be reopened.
- Open: the decode prefix-hit difference between two stack families (0.37-0.49 vs 0.70-0.74) stayed unexplained; the
  verify-graph kernel breakdown (item F) was never obtained.

## Open directions

- Not tried / not isolated here: the verify-graph kernel breakdown (item F: llr18 eager start-up crash, llr19
  `rocprofv3 --attach` no output); the DCP-only external items P11/P14/P16/P19-P24/P27 (decode was DPA4); INT4 quick
  reduce activation was not logged (llr50); the PP comm overlap garble attribution is a teammate bisect, not ours; why
  decode mem 0.95 flipped from failed (llr8) to +1.1 % (llr33) is an inference; the decode prefix-hit gap between stack
  families is unexplained.
- When the GLM-5.2 conclusions could flip: the ranked order leaned on llr7 facts (decode KV >= 0.95 for 25-28 % of the
  time, PP stages 71-76 % busy, RDMA 8 % of line rate); on a model or hardware where prefill or transfer binds, the same
  list ranks differently (inference). "Most imported knobs did not transfer" and the +-0.9/+-1 % band are GLM-5.2
  measurements; re-measure both.
- If knob-tuning stalls (e.g. llr13 +0.9, llr14 +0.35, llr28 +0.9, llr50 -0.4 % all inside the band): re-diagnose the
  binding stage (`bottleneck-localization`) and weigh structural options: P:D ratio / instances
  (`shape-pd-ratio-instances`, `deployment-shape`), decode layout DPA vs DCP (`decode-dpa-vs-dcp`), prefill parallelism
  (`prefill-pp4-tp1`), CPU KV tier (`hicache`), decode prefix reuse (`context-resend-decode-radix`), MTP depth
  (`mtp-depth`; K3 was the largest single kept step, +4.8 %).
- Cheap analysis before any costly run of a lever: (1) code: open the reader of the knob with LSP/serena and check the
  default (`peer-delta-defaults`: 3 of 4 peer deltas were no-ops) and that the target module exists in the image (the
  fused-indexer hook was a no-op on one image, llr22); (2) upstream: `gh search issues/prs` first (local fixes matched
  #45156, #45337, #42163; a critic found DCP numbers in #39215, #45499, #36990, #39768 after "none exist");
  (3) traces/logs: stage histograms, server_args dump, send/step-boundary timing. Positive examples: the DCP pack fix
  (91 % of send time in the pack, `dcp-pack-fix`), the index_share MAF (EAGLE idle draft step read another backend's
  metadata, `index-share-maf`). Negative: chunk 65536 "-9.8 %" (exact replicate equally low), a smoke +12 % gone on
  swapped halves, fused indexer 1.36x op but -1.5 % e2e (llr42). Skip the run if the knob is a no-op or already
  upstream (or, inference, acts on a stage with a small share); run it when each hypothesis predicts a distinct outcome.

## Sub-items

### idea-ranking-ledger - Rank imported ideas against the measured limiter; keep a master ledger

[agnostic] What: one ledger, one row per optimization, source-tagged, with run id, result vs the previous best and an
explicit status; plus a ranked plan for imported idea lists.
- Ledger structure (GLM-5.2, from 10-23): A applied/measured in run order (53 numbered items at release); B the external
  report's P1-P28 not covered in A; C items of a teammate's PR analysis new to us; D other candidates; E schedule;
  F status at machine release and next plan. Status vocabulary KEPT, NEUTRAL-KEPT, REJECTED, FAILED, N/A, TODO, OPEN,
  NO (with reason). It prevents re-running rejected ideas and makes vendor lists auditable.
- Ranking facts used for the 10-24 plan (llr7, C80): decode KV usage mean 0.81-0.83, >= 0.95 for 25-28 % of the time;
  from mid-run usage 0.89-0.91 with transfer-req 13 -> 25, running 54 -> 33, prefill batches/s 2.1 -> 1.2; decode step
  51 ms (verify <= 42 ms); prefill PP stages 71-76 % busy with 88-101 ms CPU-handshake gaps; RDMA 8 % of line rate.
  Order: A1 graph capture set -> A2 decode mem -> C PP async batch depth -> B decode radix + session affinity -> D
  stream-interval 30 -> E CLIP 8 -> F verify-graph breakdown -> G INT4 quick reduce / MTP K3. Outcomes: table above.
- Peer-kit differential: a parallel session's known-good stack had four numerics deltas; three were no-ops on our image
  by code read (`SGLANG_ROCM_FUSED_DECODE_MLA=0` = default false; `SGLANG_OPT_USE_TILELANG_INDEXER=1` = set True by a
  model hook when unset; `SGLANG_OPT_USE_JIT_NORM=0` = string absent). The surviving delta (`--disable-custom-all-reduce`)
  was the answer. The peer's base image was itself a delta.
- Sensitivity models instead of promised gains: chunk doubling S = 1/((1-f)+f/2) for overhead fraction f (25 % ->
  14.3 %, 50 % -> 33.3 %); cache: at C80 miss 5.0877 %, +1 pp hit cuts miss work 19.66 %. Labelled sensitivity; the
  8K-chunk experiment then showed f was not dominant (second-hand, teammate analysis).
- Prior-work judging (Infera PR #208 skill text): a number transfers only within the same model, engine version and
  hardware; a different GPU, image or model is a reason to re-measure, not to copy.

### research-adversarial-verify - Research workflows with adversarial verification before GPU time

[agnostic] What: parallel readers over code and data, a synthesis, then an adversarial verifier and a completeness
critic; only verified claims drive runs.
- Shapes used: 5 angles + synthesis + critic (ranked hypotheses H1-H11 for two faults on two legs, each next run designed
  to split several: E0 no-model micro-repro, E1 relaxed run removing four hypotheses together, E2 fixed target, E3 group
  bisect, E4 retest); 3 analysts + synthesis + 2 adversarial reviewers + adjudicator (only findings both reviewers
  reproduced survived; refuted claims listed explicitly); per-report `.verify` files re-deriving claims first-hand;
  5 code+data readers + verify + plan + critic before the transfer-tuning rounds (stage definitions, sender structure,
  no-op envs; critic listed untested hypotheses).
- Refutations that changed decisions: see the Result table (best-TTFT evidence false; per-rank running cap bound on
  DP3; graph ladder clipped to 16; an "index_share no gain" claim was a protocol mismatch). Another verify found wrong
  citations and missing facts (decode token usage only 0.27-0.45 at C40).
- Pre-registered prediction: "restoring fused top-k will fix the garbling" was written before the test and falsified
  (3/3 still garbled with `SGLANG_DSA_FUSE_TOPK` unset); a three-deployment table left simulated acceptance as the only
  aligned variable.
- Falsifiable bottleneck report (llr7r): decode torch trace (40 steps), prefill trace (20 steps), 1 s NIC/CPU/GPU
  probes, py-spy; every statement labelled Measured / Inference / Unknown, numbers re-derived by a verifier agent,
  ending with ranked one-variable experiments each with a confirming measurement. Caveat: short captures (2 s decode,
  ~9 clean prefill batches, 133 s probes).
- Residual risk: research inferred "TP4/DP4 passes" for a startup validation; only the launch found it rejects
  (round pc48, fixed with a one-line patch in pc48b).
- Verify the write-ups too: an independent claim-by-claim check of the GPU-fault analysis found 13 pass / 2 fail, both
  corrected before the document was used.

### debug-loop - Debug loop for bring-up, crash and regression

[agnostic] What: the iterative-debug-loop discipline applied to PD bring-up, GPU faults and garbles.
- Shape: written pass/fail target (e.g. no degenerate tail, nonce reproduced, accept length >= 2.0); read materials
  first; loop run -> check -> diagnose with evidence -> fix -> rerun, changing as few things as possible; evidence from
  logs/traces of all components, source reads (top-down and bottom-up), a differential reference (peer kit, last
  known-good, recorded known-bad outputs), version-matched docs. A fix you cannot explain is not a fix.
- Strategy by experiment cost: direct iteration when the approach is documented; progressive hardening (shell check ->
  minimal program -> single-node stable variant -> full run) in a fuzzy space; decomposition to test modules when e2e is
  expensive; bisection once the space is closed.
- Each round states the hypothesis, the one variable, and what each outcome would mean; flags of every round extracted
  from each engine's own dump.
- Expensive runs test several hypotheses: attach behaviour-neutral diagnostics (lean debug agent naming the kernel,
  env-gated guard counters, full-hour telemetry, a control replicate) but keep one performance variable per run
  (caveat: one run changed three things and confounded performance).
- Recording: one directory per round (commands, hypothesis, logs, result) indexed by one working_process file.
- Wrong turns recorded so they are not repeated: blaming custom AR, then the image layer, after a 1-difference diff
  (both refuted); reporting an empty override as "identical" without resolving the model default; trusting a general
  docstring about where a seed is computed; adopting a mechanism without checking its gate; reading a parked warm-up
  counter as a stall; quoting a pre-fault maximum as the whole-run peak; claiming an identical upstream signature from
  one matching log line; not reading the repo's own issue register first.
- Keep findings separate when the data says so: a proposed unified theory (an RCCL start race explains everything) was
  refuted by single-leg runs that still segfaulted; recorded as two findings.
- Crash input: the last logged batch before an async abort was not the crashing call; a one-process-per-case sweep
  (cold triton cache, model-like strided layout) showed only M=256 with a hand config aborts; the fix was not deployed
  until evidence discriminated it. The first micro-repro attempts hung (container unkillable, the kernel library's
  import blocked in rocminfo) until the driver had finished tearing down the previous stack: wait for teardown before
  a repro on the same GPUs.
- Fault localization ladder and garble bisect: child methods `gpu-fault-localization`, `garble-bisect-method`.

### agent-team-ops - Running the campaign with agent teams

[agnostic] What: how the leader, workers, watchdogs and scripts were arranged.
- Poll protocol: leader polls every ~20 min, mission re-injected every 10 min, watchdog every 10 min during service and
  benchmark; a first sighting is only recorded and re-checked at the next poll, then the leader intervenes (e.g. a
  prep not produced after two polls -> the leader wrote the env and dry run). Do not wake idle finished agents; ask an
  idle agent with an incomplete deliverable whether it is blocked.
- Mailbox blocking: a watcher in long sleep loops never processed 3 rescope messages and was replaced by one using short
  calls every 10 min; keep waits <= 5 min. The Bash tool truncates sleeps at 10 min.
- Stale reports: idle notices arrived minutes stale and once got a blocked teammate recorded as negligent; timestamp the
  message body and push state changes to blocked teammates.
- Briefs: a teammate stalled ~1 h because its brief did not authorise modifying scaffolding; another brief told a
  teammate to pass a parameter the script does not have. State write scope, escalation path, delete rules, and tell
  agents to read a tool before following instructions about it. Re-reading a rule is not applying it: convert recurring
  warnings into hard gates in scripts.
- Stray files: analysis/verifier subagents left helper files outside the sanctioned workspace on several hosts and one
  workflow code agent hung for hours; they were reported, not deleted.
- Round scripts: orchestrator (df on both nodes -> launch chain -> poll status for "bench ok A1", abort on fail/STOP ->
  kill chain, stop clients and stack -> loop until both nodes show zero own containers and zero GPU pids); liveness
  guard (stop own client if the decode logs no batch line for 300 s or a fatal HSA/HIP line, armed only after the
  profiling phase); queue (run site files back to back, a STOP file halts before the next launch). Write the operating
  rules into the task file so a resumed agent inherits them (e.g. logs contain binary bytes, so `strings | grep`; pass
  config deltas through the one config file both the launcher and the benchmark client read); check disks before each
  launch (a node was once lost to a full disk).
- Metric traps in the ledger: `rocm-smi --showmemuse` reports memory activity %, not VRAM occupancy; a wrong ledger
  entry based on it had to be corrected.

### packup-upstream - Pack-up, desensitization and upstreaming

[agnostic] What: making each milestone reproducible and sending fixes upstream.
- Pack-up layout `<experiment>.packup_<YYYYMMDD>/`: README (goal, criteria, result table, map), REPRODUCE (ordered
  commands, prerequisites, expected output), environment (hardware incl. driver/ROCm and RDMA fabric; image tag + digest;
  git SHAs), scripts/ (verbatim), patches/ (each with what/why/how/context), results/ (machine readable), notes
  (gotchas). Seven essentials: time; purpose + spec + criteria; environment; exact commands; dependency absolute paths;
  secrets by name and source only; explanatory notes. Copy, never move; ask before adding files > 4 MB or logs; index big
  logs instead of copying.
- Cold-read verification by a second agent: re-read scores from source JSONs and match results.csv, recompute deltas,
  sha256 every script against the original, add missing helpers, regex secret scan (also inside .gz).
- Upstream: port to upstream main, minimal unit test that fails without the fix, PR body states what was and was not
  measured (first two: sglang #45483 idle-batch fix and #45484 offloader is_shuffled, both with unit tests failing on
  origin/main, opened 2026-10-21; #45483 was later closed as a duplicate of the earlier #45156); track each local
  patch's upstream state (e.g. the GTT HiCache PR #42553 merged 10-12: check whether your base already contains a fix before carrying the local patch); search for duplicates first and contribute evidence instead (local fixes matched existing upstream PRs
  #45156, #45337, #45524, #46424, #45796, #45453, #42163); historical hardware evidence reused when the production delta
  is verified identical (AST / line equality); workaround-style fixes filed as issues. Gates: maintainer `run-ci` label
  (skipped jobs are not passes), title format `[Type] [Hardware] scope: title`, DCO Signed-off-by with no assistant
  co-author trailer, Mooncake requires human line-by-line review of AI-assisted changes. The reference campaign's wins
  were split into independent default-off Infera PRs (#184-#188; second-hand), with negative-result features kept as off
  switches; the 4+4 PD example kit landed as Infera PR #210 (merged).
- Handoffs (Infera PR #208 format, OPEN): reproducible content = README sections Purpose / How to run / Result /
  Environment / Watch out + items result, env, command (+x); hosts, paths and people replaced by placeholders by the
  author (the tool scrubs only its META and scans for secrets; that content files are not path-scrubbed is an inference
  from the docs, not code-verified); validators strict on structure, never on exact numbers (closed-loop mixes vary > 3 %).
  Packing steps: `astk inspect` (kinds/validators) -> `astk template` -> fill -> `astk audit` -> `astk check` (never edit
  a validator to pass) -> `astk seal`; when publishing, tag the summary with engine, model, hardware, workload and the
  headline metric so a later prior-work search finds it. Write traps as "symptom -- cause -- fix".

## Sources

- Optimization ledger (2026-10-23..28), sections A-F; priority plan after the external review (2026-10-24).
- Pack-ups: llrepro-atomdyn-tune (2026-10-25: plan, llr7r trace report + profiling script), llrepro-ppcomm-c88
  (2026-10-25), llrepro-c104-tail (2026-10-28: guard, queue scripts), ppda-pp4-dpa4 (2026-10-23: orchestrator),
  mtp-garbled-decode-rootcause (2026-09-18: notes, working process, flags-by-round), p8d8 agentx-sweep (2026-09-20),
  agentx-t2sweep-simacc (2026-09-20), DSA top-k/indexer bug analysis (2026-09-19, sections 5 and 10),
  samenode-p4d4 agentx-c40 (2026-09-22), samenode-triton-idxshare c40-full (2026-09-23),
  samenode-v0521 agentx-c44 (2026-10-10: working process R003/R007/R024, poll log, task file),
  v0521-1p1d agentx-c44 (2026-10-12: working process R007/R029/R042), v0521-cap-c44c48 (2026-10-13: plan v2,
  R2/R3 verify files), v0521-prefill-complete (2026-10-14: notes section 2, cold-read verification),
  v0521-hicache-sensitivity (2026-10-14), v0521-g4tune-xfer (2026-10-20: research workflow), dcp4-pd (2026-10-22:
  research critic, InferenceX PR sweep), v0521-baseline-xnode-g3g4 (2026-10-22: PR bodies), patch-inventory
  (2026-10-27/28: PR status, evidence and constraints).
- Teammate notes: upstream PR plan and P8D8 C80 recovery analysis (second-hand).
- Skills: iterative-debug-loop, experiment-result-packup; Infera PR #208 (head 50440c46) skill docs.
