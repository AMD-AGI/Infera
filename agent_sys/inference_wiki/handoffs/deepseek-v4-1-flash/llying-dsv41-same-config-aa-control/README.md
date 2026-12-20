# DeepSeek-V4.1 Flash same config aa control

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:ab-control` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSV4.1, DP2 TP1 each service on separate two-GPU pairs in single MI355X node, nightly44d, candidate-labelled side actually unchanged stock config, starts 90s later with different PIDs. Jobs UB1/UB2 swapped physical pair allocation; each is a diagnostic A/A.

Original run identities: `cr-UB1-020-aal-44d-r1b-1214T0819`, `cr-UB2-020-aal-44d-r2b-1214T0817`.

## Results

Identical configurations run simultaneously on two GPU pairs: UB1 prefill 76,420.7 vs79,713.8 total tok/s +4.3%, TTFT p50 1457.8vs1701.2ms; UB2 swapped pair74,816.9 vs77,283.7 +3.3%, TTFT p50 1244.8vs1538.7ms. All loads0 failures. Demonstrates same-config spread due to pair/start/order and co-tenant timing, motivating same-pair A/B/A. Do not assume any actual optimization.

Comparison: A/A two stock matched configurations and two swapped-order runs; estimate methodological noise and identify order-dependent bias.

Validation: Original raw result.txt records fail0 across prefill/decode/decode512 and GSM8K1319 results (.962/.960 and .956/.966), acceptance lengths; paired config.txt files and source report confirm same config. Not a serving optimization result.

### Retained output and validation examples

- [004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt](content/items/artifacts/004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt)
- [007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt](content/items/artifacts/007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt](content/items/artifacts/002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt)
- [003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt](content/items/artifacts/003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt)
- [005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt](content/items/artifacts/005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt)
- [006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt](content/items/artifacts/006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt)
- [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh)
- [009-pr_aba.sh](content/items/artifacts/009-pr_aba.sh)
- [010-pr_aba_analyze.py](content/items/artifacts/010-pr_aba_analyze.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `W=${WIKI_PATH_002}; source $W/scripts/env.sh` | [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh) (line 30) |
| `WIKI_PATH_003` | `KITDIR=${WIKI_PATH_003}` | [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh) (line 36) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Raw per-request and service logs from successful A/A not committed, but actual original system-produced paired result and config files survive.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-aal-44d.spec](content/items/artifacts/001-aal-44d.spec)
- [002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt](content/items/artifacts/002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt)
- [003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt](content/items/artifacts/003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt)
- [004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt](content/items/artifacts/004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt)
- [005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt](content/items/artifacts/005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt)
- [006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt](content/items/artifacts/006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt)
- [007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt](content/items/artifacts/007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt)
- [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh)
- [009-pr_aba.sh](content/items/artifacts/009-pr_aba.sh)
- [010-pr_aba_analyze.py](content/items/artifacts/010-pr_aba_analyze.py)
- [011-REVIEW-1214-PRs.zh-CN.md](content/items/artifacts/011-REVIEW-1214-PRs.zh-CN.md)
