# GLM-5.2 dsa backend triton pd

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:sparse-mla` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 28 GLM-5.2 SGLang historical image, 16 MI355X, P8D8/TP8/DP8, C80 3600-second AgentX simulated acceptance 3.61; old P initial scoring, R1, P/D affinity, D radix and P HiCache1.5 held fixed. Acceptance independently checked in genuine non-simulated probes.

Original run identities: `rb`, `b4`, `rb-gate`, `b4-gate`.

## Results

Matched same-node C80 RB→B4 replacing TileLang with Triton DSA on both P/D: output throughput 166.33451→171.94908 tok/s/GPU (+3.38%), successful requests 10,186→10,728 (+5.32%), mean TTFT 6.53584→4.65424 s (−28.79%); 8,995 matched trace turns with comparable input and output length had −47.75% P queue and −37.07% P forward envelope. Candidate gate passed real acceptance with 16/16 correct and all 8 P/D ranks covered.

Comparison: RB and B4 use same node pair and same KV capacity (P 3,143,424, D 3,003,264 tokens/rank), same trace replay, backend is the intended changed variable on both P/D. Match request identity, input ≤8 tokens and ≤0.1%, equal actual output length. No independent P-only or D-only attribution.

Validation: Directly inspected raw b4-gate and rb-gate placement-answer-probe.json: both passed=true, real_acceptance=true, 16 correct, eight P targets and eight D targets. B4 REVIEW.json checks_passed=true; P/D matched records and engine identity held. Independent gate exists despite prior exclusion claiming missing correctness. Finite answer probe is the run-specific acceptance gate, not a comprehensive accuracy claim.

### Retained output and validation examples

- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)
- [010-placement-answer-probe.json](content/items/artifacts/010-placement-answer-probe.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-config.sh](content/items/artifacts/003-config.sh)
- [004-config.sh](content/items/artifacts/004-config.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"model": "${WIKI_PATH_001}",` | [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json) (line 6) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [003-config.sh](content/items/artifacts/003-config.sh) (line 2) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [004-config.sh](content/items/artifacts/004-config.sh) (line 2) |
| `WIKI_PATH_004` | `"run": "${WIKI_PATH_004}",` | [005-REVIEW.json](content/items/artifacts/005-REVIEW.json) (line 2) |
| `WIKI_PATH_005` | `"run": "${WIKI_PATH_005}",` | [006-REVIEW.json](content/items/artifacts/006-REVIEW.json) (line 2) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
