# Methodology: tuning flow, measurement discipline, bottleneck localization

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the **area overview** of the methodology branch of the PD-AgentX knowledge tree. It holds no lever of its own; it groups five handoffs that together say *how* to run a throughput campaign on a prefill/decode disaggregated (PD) deployment of a new model, independent of which levers end up paying:

| child handoff | one-line role |
|---|---|
| `model-intake` | characterize the model before the first run (dtype inventory, per-token KV cell, compute budget, feature switches, silent defaults) |
| `tuning-flow` | the ordered flow (steps 0-8) and the objective agreed per phase; seed of the agent_sys task `pd_agentx_tuning` |
| `measurement-discipline` | is a delta real: one variable per run, live-config proof, noise band and replicates, warm vs fresh protocol, multi-metric judgement, metric semantics |
| `bottleneck-localization` | name the binding PD stage: five queue states, Little's-law residence with closure, resource evidence, matched-load step time, "move it to confirm" |
| `campaign-process` | how the multi-week campaign is organised: ranked idea ledger, adversarial research, debug loop, agent teams, pack-up and upstream |

Where it applies: any closed-loop, multi-turn, long-context agentic workload (InferenceX AgentX here) served with a prefill leg, a KV-transfer stage and a decode leg; any model, any parallel shape, any engine that exports per-stage queue gauges and latency histograms. Transferability: **[agnostic]**. The GLM-5.2 numbers quoted below are examples and do not transfer (they are GLM-5.2-MXFP4 on MI355X, SGLang + Mooncake, simulated MTP acceptance).

## Source and conditions

Original recorded handoff: `methodology`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| model-intake: KV cell measured vs arithmetic (decode main pool) | 55,228 B/token (+708 B/token draft pool) | 55,224 B/token |
| warm-stack-protocol: e2g A2 vs A1, same-node C40 | 22,114 | 19,640 |
| bottleneck-localization: Little's-law closure | 0.05-0.28 s (9 windows) | client e2e - TTFT |
| capacity-probe-truncation: prefill-only expert8 | 25,905 | q1 22,306 |
| gap-analysis-vs-reference: llr1 reproduction | 37,392 | teammate 37,310 |

## Procedure

The branch is applied in the order of `tuning-flow`; the other four children are the instruments that each step
calls. `items/command` is a dispatcher that names the child command for every step (it calls the children's
`items/command` scripts under `${KB_DIR}` = `<handbook>/handoffs`, i.e. the skill directory's `handoffs/`, or
`$AGENT_SYS_TASK_PACKAGE/assets/handbook/handoffs` in a task run).

The tables and steps below are guidance, not gates. The checks in the task (summary fields, live audit, token diff)
are a minimum bar that saves tokens and GPU hours; polishing trivia beyond them is a waste. The hard lines are safety
(no deletion outside your own work dir, disk checks) and correctness (simulated acceptance is never correctness;
a knob counts only when the running process shows it). GLM-5.2 results are priors to test, not rules to follow.

### Decision guide (which child applies when, in what order, with its measured effect on GLM-5.2)

| order | when | child (part) | output worth having before moving on | measured effect / what it caught on GLM-5.2 | evidence |
|---|---|---|---|---|---|
| 0 | once per model, before run 1 | `model-intake` | intake card C1-C8: weight dtype per group (target vs draft), KV cell per pool, T and G of the decode shape, per-layer op table, feature flags as default / launcher / live | KV cell 55,224 B/token by arithmetic vs 55,228 measured (0.01 %) + 708 B/token draft pool; only target routed experts MXFP4 (draft experts, attention, indexer bf16); `index_share_for_mtp_iteration` true in config.json (an empty override meant ON); NextN draft silently lost shared-experts fusion | experiment + code-read |
| 3 | when a stronger external number exists | `tuning-flow` step 3 -> `bottleneck-localization` child `gap-analysis-vs-reference` | reference kit reproduced within the noise band (score, qps, ISL); stage-by-stage gap list | llr1 37,392 vs teammate 37,310 (+0.2 %), qps 2.557 vs 2.553; own stack ppda1 34,288 gap located in decode pre-allocation wait -> router R2 gave 36,543 (+6.6 %) | experiment |
| 5 | at every operating point | `bottleneck-localization` | five-state table, Little's-law residences with closure, two resource evidences, a "move it" confirmation | closure 0.05-0.28 s over 9 windows; capacity probe (child `capacity-probe-truncation`): prefill-only freed KV 25,905 vs 22,306 (+16.1 %), capped control 22,489 -> prefill KV capacity, not MoE compute; the binding stage differed at each of seven successive reads (child `bottleneck-history`) | experiment |
| 6 | for every candidate lever | `campaign-process` (`idea-ranking-ledger`, `research-adversarial-verify`) | ledger row; candidates ranked by probability x size against the measured limiter; research claims re-derived by a verifier | 10 of 14 runs sourced from external recipes or the teammate kit were rejected, neutral or failed (own count, depends on source tagging); 3 of 4 peer-kit env deltas were no-ops (greps, no runs); 4 decision-relevant research claims refuted before GPU time | experiment + code-read |
| 7 | every run | `measurement-discipline` (`one-variable-discipline`, `live-config-verification`, `judge-beyond-score`, `metric-semantics`) | site file = parent + one change; dryrun token diff; live audit (server args, container env, router config, per-rank engagement line); one summary row (score, qps, ISL, TTFT, TPOT, hits, stage p50/p90) | Compare workload mix and stage occupancy; no-op knobs found (env read nowhere, module path absent, presence-only getenv, renamed env) | experiment + code-read |
| 8 | when a run crashes, garbles or regresses | `campaign-process` (`debug-loop`) | written pass/fail target, known-good reference, one change per pass, >= 3 evidence sources | method; a single surviving config diff was not the cause in one case (non-deterministic defect) | experiment |
| 9 | each milestone | `campaign-process` (`packup-upstream`) | pack-up with seven essentials, cold-read sha256 check; upstream PR only with isolated evidence after a duplicate search | upstream round: 11 owned core PRs (5 ready, 6 draft) + 2 issues; 7 local patch families already covered upstream | experiment |

### Procedure (ordered)

0. Analyze before any costly run (every lever that costs GPU hours): name the competing hypotheses, then combine
   (a) a code read of the engine path (LSP / serena symbols), (b) an upstream search (`gh search issues/prs`,
   changelogs), (c) the run's own traces, logs and 5-s metrics. Book the GPU run only when its outcome can separate
   the named hypotheses. GLM-5.2 examples: send-path sub-timers showed the DCP pack at 91 % of send time before any
   fix (`dcp-pack-fix`); a one-knob bisect plus a code read located the index_share fault in a stale-metadata idle
   draft (`index-share-maf`); see `## Open directions` for the negative cases.
1. Intake (`model-intake`): fill the card; prove each feature flag from the running engine on both legs.
2. Objective and gate (`tuning-flow` step 1): write the phase objective and its constraints into the brief; run the
   correctness gate with `SGLANG_SIMULATE_ACC_LEN` unset; only then restart with simulated acceptance for timing.
3. Protocol and noise (`measurement-discipline`): fix window (3600 s), warm-up (10 requests per lane), fresh vs warm;
   2-3 unchanged replicates of the reference; write the spread into the ledger header.
4. Reference (`tuning-flow` step 3, `gap-analysis-vs-reference`): reproduce the strongest recipe verbatim; accept it
   when score, qps and ISL land within the band; gap-analyze your stack against it per stage before adding levers.
5. Sweep (`concurrency-sweep`): bracket the peak; read the decode pre-allocation-wait fraction with the score.
6. Localize (`bottleneck-localization`): five states, residences, closure, two resource evidences, confirm by moving
   it (one-leg probe, P:D change or concurrency step, prediction written first).
7. Rank and run (`campaign-process`, `measurement-discipline`): ledger row per idea, ranked against the measured
   limiter; one variable per run with dryrun + token diff + live audit; judge on the multi-metric row.
8. Re-sweep and re-localize after a structural win or a large kept change; debug loop on any crash, garble or
   regression. When about three consecutive kept-or-neutral one-knob runs each gain less than ~2x the noise band
   (GLM-5.2: < ~2 %), and every ~5 scored runs regardless, step back: re-diagnose the binding stage and weigh a
   structural option (see `## Open directions`); keep some budget for exploratory runs.
9. Pack up each milestone; upstream with isolated evidence.
10. Re-qualify correctness of the final stack; report the perf number and the garble-free envelope separately.

### Decision rule (shared by all children)

Keep a change if the gain exceeds the measured replicate spread at that operating point (GLM-5.2 4+4 stack: +-0.9 %
at C80, +-1 % at C104; two unchanged runs differed by up to 1.6 % pairwise, so a single-run delta below ~2 % is
unresolved until replicated) **and** it survives a replicate or qps / TTFT / stage histograms move the same way without
overlap; reject if worse beyond the spread; otherwise neutral (carry it only if it frees a resource a later lever
needs, and say so in the ledger). A reading of the bottleneck needs two direct evidences; a research or code-read
claim needs an independent re-derivation or a dry startup before it books GPU time.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
