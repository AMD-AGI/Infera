# GLM-5.2 vLLM gate acceptance outlier analysis

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `role:diagnostic` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm, actual independent gate runs, Nov24. Temperature0 not sufficient for deterministic request lengths across different batch composition.

Original run identities: `a21-A1`, `a21-A2`, `a25-S`, `gate-accept-fit`.

## Results

Identical same-node target-only top-k gates a21 A1/A2 real acceptance3.392 vs3.519 (3.7% variation) caused by random max-length runaway responses (1 vs4). Across13 gate repeats fitted non-runaway acceptance stock3.352, all-layer Triton3.356, runaway3.970. Production shadow test then confirms exact selected values apart from ties. Corrected initial erroneous precision/acceptance attribution.

Comparison: Same configuration repeated and grouped by candidate/response cap; preserve actual unadjusted gate metric and use fit only to analyze cause. Actual qualification uses independent gate result and policy.

Validation: Original `gate-accept/fit-1124-1915.txt` and source 13 gate results; actual `a25/S/shadow-lines.txt` verifies selected value parity/tie differences. Source `gate_accept_fit.py` derives per-group acceptance; no fabricated score correction.

### Retained output and validation examples

- [001-fit-1124-1915.txt](content/items/artifacts/001-fit-1124-1915.txt)
- [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py)
- [003-gate_mix.py](content/items/artifacts/003-gate_mix.py)
- [005-shadow-lines.txt](content/items/artifacts/005-shadow-lines.txt)
- [006-gate.txt](content/items/artifacts/006-gate.txt)
- [007-probe-stats.out](content/items/artifacts/007-probe-stats.out)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py)
- [003-gate_mix.py](content/items/artifacts/003-gate_mix.py)
- [004-test_topk_shadow.py](content/items/artifacts/004-test_topk_shadow.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R = os.environ["WIKI_PATH_001"]` | [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py) (line 15) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Original complete per-request response lengths may be in other gate artifacts; retained fit output and tests retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-fit-1124-1915.txt](content/items/artifacts/001-fit-1124-1915.txt)
- [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py)
- [003-gate_mix.py](content/items/artifacts/003-gate_mix.py)
- [004-test_topk_shadow.py](content/items/artifacts/004-test_topk_shadow.py)
- [005-shadow-lines.txt](content/items/artifacts/005-shadow-lines.txt)
- [006-gate.txt](content/items/artifacts/006-gate.txt)
- [007-probe-stats.out](content/items/artifacts/007-probe-stats.out)
- [008-README.zh-CN.md](content/items/artifacts/008-README.zh-CN.md)
