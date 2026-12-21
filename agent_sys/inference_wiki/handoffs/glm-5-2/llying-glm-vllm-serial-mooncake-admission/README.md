# GLM-5.2 vLLM serial mooncake admission

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kv-transfer` `bottleneck:stability` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4, cache-aware prefill scheduling, vLLM Mooncake, Nov 17–19 2026. Serial setting adopted for Python and later Rust router.

Original run identities: `s2b`, `s4`, `s10`, `s13`, `J3`.

## Results

Concurrent two-leg dispatch with cache-aware prefill admission stalled s2b: 0 running, 76 queued, 99.7% P KV, zero prompt throughput and client responses frozen >1 min. s4 and subsequent series used ordered dispatch plus admission 128/0 with no repeat of that stall; s10 36,265, s13 42,724 and J3 43,269 total tok/s/GPU completed. This is an observed stability result with a bundle of controls and tested dispatch semantics, not an isolated throughput gain.

Comparison: Failed s2b concurrent dispatch vs stable s4 ordered dispatch with same cache-aware policy family, while s4 also changed copy descriptor cap and API-server count. Later s10 Rust serial path and J3 stable. No isolated device-level measurement of the hypothesized circular wait.

Validation: Source U16 functional CI 3055 Python and 370 Rust tests vs baselines 3054 and 369. New Rust test checks decode is never posted before prefill reply and never after failed prefill; Python checks topology/transfer IDs. J3 score and health retained, s9 smoke and s4 score retained. Adopted in successful full deployments with independently tested real model acceptance.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Original s2b full raw failing run not tracked; source report gives exact observed stall. Successful s4, s10 and J3 artifacts and tested U16 semantics survive. No need to publish failed Handoff.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-agentx_conc104.json](content/items/artifacts/002-agentx_conc104.json)
- [003-engine-config.env](content/items/artifacts/003-engine-config.env)
- [004-replay-command.txt](content/items/artifacts/004-replay-command.txt)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-pd1_up.sh](content/items/artifacts/007-pd1_up.sh)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-agentx_conc104.json](content/items/artifacts/010-agentx_conc104.json)
- [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [013-summary.txt](content/items/artifacts/013-summary.txt)
