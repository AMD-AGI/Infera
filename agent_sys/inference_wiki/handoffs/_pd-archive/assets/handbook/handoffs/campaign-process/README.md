# Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the way a multi-week PD-disaggregated tuning campaign was run, independent of any single lever. It covers five inline sub-items: a ranked idea ledger kept current (`idea-ranking-ledger`), research verified adversarially before it drives GPU time (`research-adversarial-verify`), an explicit debug loop for bring-up, crash and regression (`debug-loop`), running the work with supervised agent teams and scripted round guards (`agent-team-ops`), and reproducible pack-ups plus upstream PRs (`packup-upstream`).

Transferability: **[agnostic]**. Nothing here depends on GLM-5.2, MI355X, SGLang or Mooncake; the examples do.

Context: the historical serving study used a controlled experiment ledger, explicit baselines and recorded review decisions. Retain the reusable measurement and coordination procedure independently of its historical performance candidates.

Takeaway for a new model: 1. Keep ONE master ledger, one row per optimization: source tag, run id, result vs its parent, status (KEPT / NEUTRAL-KEPT / REJECTED / FAILED / N/A / TODO / OPEN / NO with a reason). Import external recipes as a ranked hypothesis list scored against YOUR measured bottleneck, then run them one variable at a time. Before a research claim drives a run, have an independent verifier re-derive it from raw data. Verifications here refuted decision-relevant claims (a "best TTFT" that was not, a "cap rarely hit" that bound on one DP rank) and re-ordered the lever plan. Label every claim measured / inferred / unknown; a code-read inference still needs a cheap startup check (one inferred "passes" validation killed the first launch). 3. Debug non-trivial failures in a loop with a written pass/fail target, one change per pass, several evidence sources and a known-good reference to diff against whenever one exists. A single surviving config difference is a candidate, not a cause. 4. Script every round end to end (disk check -> launch -> wait for the first benchmark arm -> stop -> verify both nodes are clean), add a liveness guard, and supervise agents with a poll rule (record a first sighting, intervene on the second). 5. Pack every milestone so a stranger can reproduce it, verify the pack by a cold read (sha256, re-derived numbers), and upstream fixes only with isolated evidence after a duplicate search. Stack throughput measured with simulated acceptance is never patch evidence.

## Source and conditions

Original recorded handoff: `campaign-process`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| first ranked round overall | 43,399 (llr21 mean) | 41,679 (llr7) |
| peer-kit numerics deltas audited by grep | 3 of 4 no-ops | peer known-good P4D4 kit |
| adversarial verify of capacity research | 4 decision-relevant claims refuted | research reports R1-R5 |
| research inferred validation passes (pc48) | startup ValueError |  |
| upstream filing round | 11 owned core PRs (5 ready, 6 draft) + 2 issues |  |

## Procedure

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

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
