# Campaign process: idea ranking ledger, adversarial research, debug loop, agent teams, pack-up and upstream

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/campaign-process/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the way a multi-week PD-disaggregated tuning campaign was run, independent of any single lever. It covers five inline sub-items: a ranked idea ledger kept current (`idea-ranking-ledger`), research verified adversarially before it drives GPU time (`research-adversarial-verify`), an explicit debug loop for bring-up, crash and regression (`debug-loop`), running the work with supervised agent teams and scripted round guards (`agent-team-ops`), and reproducible pack-ups plus upstream PRs (`packup-upstream`).

Transferability: **[agnostic]**. Nothing here depends on GLM-5.2, MI355X, SGLang or Mooncake; the examples do.

Context: the historical serving study used a controlled experiment ledger, explicit baselines and recorded review decisions. Retain the reusable measurement and coordination procedure independently of its historical performance candidates.

Takeaway for a new model: 1. Keep ONE master ledger, one row per optimization: source tag, run id, result vs its parent, status (KEPT / NEUTRAL-KEPT / REJECTED / FAILED / N/A / TODO / OPEN / NO with a reason). Import external recipes as a ranked hypothesis list scored against YOUR measured bottleneck, then run them one variable at a time. Before a research claim drives a run, have an independent verifier re-derive it from raw data. Verifications here refuted decision-relevant claims (a "best TTFT" that was not, a "cap rarely hit" that bound on one DP rank) and re-ordered the lever plan. Label every claim measured / inferred / unknown; a code-read inference still needs a cheap startup check (one inferred "passes" validation killed the first launch). 3. Debug non-trivial failures in a loop with a written pass/fail target, one change per pass, several evidence sources and a known-good reference to diff against whenever one exists. A single surviving config difference is a candidate, not a cause. 4. Script every round end to end (disk check -> launch -> wait for the first benchmark arm -> stop -> verify both nodes are clean), add a liveness guard, and supervise agents with a poll rule (record a first sighting, intervene on the second). 5. Pack every milestone so a stranger can reproduce it, verify the pack by a cold read (sha256, re-derived numbers), and upstream fixes only with isolated evidence after a duplicate search. Stack throughput measured with simulated acceptance is never patch evidence.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/campaign-process/items/env/environment.md)

## Results

- **first ranked round overall** — 43,399 (llr21 mean) (reference: 41,679 (llr7)).
- **peer-kit numerics deltas audited by grep** — 3 of 4 no-ops (reference: peer known-good P4D4 kit).
- **adversarial verify of capacity research** — 4 decision-relevant claims refuted (reference: research reports R1-R5).
- **research inferred validation passes (pc48)** — startup ValueError.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/campaign-process/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/campaign-process/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/campaign-process/README.md)
