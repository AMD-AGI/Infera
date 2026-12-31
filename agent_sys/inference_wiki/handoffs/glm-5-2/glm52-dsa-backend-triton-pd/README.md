# GLM-5.2 SGLang Triton versus TileLang DSA backend in PD serving

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:sparse-mla` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure DSA backend cost under matched request turns.

## Run and environment

September 28 GLM-5.2 SGLang historical image, 16 MI355X, P8D8/TP8/DP8, C80 3600-second AgentX simulated acceptance 3.61; old P initial scoring, R1, P/D affinity, D radix and P HiCache 1.5 held fixed. Acceptance independently checked in genuine non-simulated probes.

Original run identities: `rb`, `b4`, `rb-gate`, `b4-gate`.

## Results

Matched same-node C80 RB→B4 replacing TileLang with Triton DSA on both P/D: output throughput 166.33451→171.94908 tok/s/GPU (+3.38%), successful requests 10,186→10,728 (+5.32%), mean TTFT 6.53584→4.65424 s (−28.79%); 8,995 matched trace turns with comparable input and output length had −47.75% P queue and −37.07% P forward envelope. Candidate gate passed real acceptance with 16/16 correct and all 8 P/D ranks covered.

Comparison: RB and B4 use same node pair and same KV capacity (P 3,143,424, D 3,003,264 tokens/rank), same trace replay, backend is the intended changed variable on both P/D. Match request identity, input ≤8 tokens and ≤0.1%, equal actual output length. No independent P-only or D-only attribution.

Validation: Directly inspected raw b4-gate and rb-gate placement-answer-probe.json: both passed=true, real_acceptance=true, 16 correct, eight P targets and eight D targets. B4 REVIEW.json checks_passed=true; P/D matched records and engine identity held. Finite answer probe is the run-specific acceptance gate, not a comprehensive accuracy claim.

### Retained output and validation examples

- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)
- [010-placement-answer-probe.json](content/items/artifacts/010-placement-answer-probe.json)

## Reproduction

Fix the RB and B4 placement and KV budgets. Switch both legs to Triton. Match trace turns by identifier and length, then compare P queue and forward time. Check native answers across all ranks.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-config.sh](content/items/artifacts/003-config.sh)
- [004-config.sh](content/items/artifacts/004-config.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"model": "${WIKI_PATH_001}",` | [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json) (line 6) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [003-config.sh](content/items/artifacts/003-config.sh) (line 2) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [004-config.sh](content/items/artifacts/004-config.sh) (line 2) |
| `WIKI_PATH_004` | `"run": "${WIKI_PATH_004}",` | [005-REVIEW.json](content/items/artifacts/005-REVIEW.json) (line 2) |
| `WIKI_PATH_005` | `"run": "${WIKI_PATH_005}",` | [006-REVIEW.json](content/items/artifacts/006-REVIEW.json) (line 2) |

## Limitations

The reported GPU rate counts output tokens. The 16-answer probe checks placement coverage within this configuration.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json)
- [002-agentx_conc80.json](content/items/artifacts/002-agentx_conc80.json)
- [003-config.sh](content/items/artifacts/003-config.sh)
- [004-config.sh](content/items/artifacts/004-config.sh)
- [005-REVIEW.json](content/items/artifacts/005-REVIEW.json)
- [006-REVIEW.json](content/items/artifacts/006-REVIEW.json)
- [007-matched-requests.json](content/items/artifacts/007-matched-requests.json)
- [008-comparison-baseline.json](content/items/artifacts/008-comparison-baseline.json)
- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)
- [010-placement-answer-probe.json](content/items/artifacts/010-placement-answer-probe.json)
