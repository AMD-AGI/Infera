# GLM-5.2 vLLM acceptance variation across identical quality gates

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Identify the source of acceptance variation between otherwise identical model gates.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm, actual independent gate runs, Nov 24. Temperature 0 not sufficient for deterministic request lengths across different batch composition.

Original run identities: `a21-A1`, `a21-A2`, `a25-S`, `gate-accept-fit`.

## Results

Identical same-node target-only top-k gates a21 A1/A2 real acceptance 3.392 vs 3.519 (3.7% variation) caused by random max-length runaway responses (1 vs 4). Across 13 gate repeats fitted non-runaway acceptance stock 3.352, all-layer Triton 3.356, runaway 3.970. Production shadow test then confirms exact selected values apart from ties. Corrected initial erroneous precision/acceptance attribution.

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

Compare a21-A1 and A2 response lengths and cap hits. Refit the 13 gates with capped responses identified separately, then inspect the a25-S production shadow values.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py)
- [003-gate_mix.py](content/items/artifacts/003-gate_mix.py)
- [004-test_topk_shadow.py](content/items/artifacts/004-test_topk_shadow.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R = os.environ["WIKI_PATH_001"]` | [002-gate_accept_fit.py](content/items/artifacts/002-gate_accept_fit.py) (line 15) |

## Limitations

Temperature zero did not eliminate length variation. The fitted groups explain the observed gate distribution only.

Original complete per-request response lengths may be in other gate artifacts; retained fit output and tests retained.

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
- [008-README.md](content/items/artifacts/008-README.md)
