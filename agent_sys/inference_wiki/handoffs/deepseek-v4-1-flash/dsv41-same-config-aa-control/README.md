# DeepSeek-V4.1 Flash vLLM side-by-side same-config A/A spread

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:runtime` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:analysis` `method:ab-control` `model:deepseek-v4-1-flash` `moe:routed` `scope:aggregated` `stage:p` `workload:random`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Measure the spread between two identical stock services that run side by side on one node, the second started 90 s later, as in the source's side-by-side PR comparison method.

## Run and environment

DSV4.1, DP2 TP1 each service on separate two-GPU pairs in single MI355X node, nightly 44d, candidate-labelled side actually unchanged stock config, starts 90s later with different PIDs. UB1 and UB2 ran on two different nodes with different GPU pairs (UB1: main GPUs 3,4 and pr 5,6; UB2: main 2,3 and pr 0,1) and the same start order; each is a diagnostic A/A.

Original run identities: `cr-UB1-020-aal-44d-r1b-1214T0819`, `cr-UB2-020-aal-44d-r2b-1214T0817`.

## Results

Identical stock configurations ran simultaneously on two GPU pairs of one node, the 'pr' side started 90 s later. UB1: prefill 76,420.7 vs 79,713.8 total tok/s (+4.3%), TTFT p50 1,457.8 vs 1,701.2 ms. UB2, on another node with other GPU pairs and the same start order: 74,816.9 vs 77,283.7 (+3.3%), TTFT p50 1,244.8 vs 1,538.7 ms. All loads 0 failures. On both nodes the second-started service had the higher prefill throughput. The source calls the cause unverified (start order, PID offset and the shared host CPU are candidates) and notes that a repeat on other GPUs cannot remove a bias tied to the second position, which led to the same-pair A/B/A method. Do not assume any actual optimization.

Comparison: A/A of two identical stock configurations on two nodes (UB1, UB2) with different GPU pairs and the same start order; no order-swapped run was performed. It estimates the spread of the side-by-side method, whose second-position bias cannot be separated from start order, PID offset or shared host load.

Validation: Original raw result.txt records fail 0 across prefill/decode/decode 512 and GSM8K 1319 results (.962/.960 and .956/.966), acceptance lengths; paired config.txt files and source report confirm same config. Not a serving optimization result.

### Retained output and validation examples

- [004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt](content/items/artifacts/004-cr-UB1-020-aal-44d-r1b-1214T0819-result.txt)
- [007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt](content/items/artifacts/007-cr-UB2-020-aal-44d-r2b-1214T0817-result.txt)

## Reproduction

Run the two stock specifications side by side on one node, the second service started 90 s later with a PID offset of 10000 (UB1), then repeat on a second node with other GPU pairs (UB2). Compare each side's throughput, median TTFT and native gate. A repeat on other GPUs keeps the same start order and cannot remove a bias tied to the second-started position; to compare a PR, use the same-pair A/B/A of 009-pr_aba.sh and 010-pr_aba_analyze.py.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt](content/items/artifacts/002-cr-UB1-020-aal-44d-r1b-1214T0819-main-config.txt)
- [003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt](content/items/artifacts/003-cr-UB1-020-aal-44d-r1b-1214T0819-pr-config.txt)
- [005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt](content/items/artifacts/005-cr-UB2-020-aal-44d-r2b-1214T0817-main-config.txt)
- [006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt](content/items/artifacts/006-cr-UB2-020-aal-44d-r2b-1214T0817-pr-config.txt)
- [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh)
- [009-pr_aba.sh](content/items/artifacts/009-pr_aba.sh)
- [010-pr_aba_analyze.py](content/items/artifacts/010-pr_aba_analyze.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `OVL=${WIKI_PATH_001}` | [001-aal-44d.spec](content/items/artifacts/001-aal-44d.spec) (line 4) |
| `WIKI_PATH_002` | `W=${WIKI_PATH_002}; source $W/scripts/env.sh` | [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh) (line 30) |
| `WIKI_PATH_003` | `KITDIR=${WIKI_PATH_003}` | [008-pr_ab5.sh](content/items/artifacts/008-pr_ab5.sh) (line 36) |

## Limitations

The candidate label identifies the second service in this A/A. Both services ran the same code. The start order was never swapped, and the source leaves the cause of the second-started service's +3.3–4.3% prefill throughput unverified.

Raw per-request and service logs from successful A/A not committed, but actual original system-produced paired result and config files survive.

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
- [011-REVIEW-1214-PRs.md](content/items/artifacts/011-REVIEW-1214-PRs.md)
