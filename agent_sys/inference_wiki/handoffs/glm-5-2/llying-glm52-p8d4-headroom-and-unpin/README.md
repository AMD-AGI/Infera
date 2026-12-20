# GLM-5.2 p8d4 headroom and unpin

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:e2e` `method:dpa` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 9 GLM-5.2 SGLang B4 historical recipe, MI355X P8D4 TP8/DP8 P, TP4/DP4 D, C80. Same physical node pair. This is a jointly tuned smaller-resource layout context, not a single-knob decomposition.

Original run identities: `b4-crsuse2-136-138-d4-20261009T0632Z`, `b4-crsuse2-136-138-d4-ponly-g64-m090-20261009T0848Z`.

## Results

Constrained 12-GPU P8D4 C80 instance recovered from 19,259 to 21,081 total tok/s/GPU (+9.5%) when switching from both-leg session pinning to P-only and increasing per-D-rank KV headroom from 2,111,808 to 2,378,624 tokens/rank (+12.6%) via graph batch cap 64 and mem fraction 0.90. TTFT p50 6.28→3.76 s, p90 57.23→45.79. D-hot/cold co-occurrence 52%→36%; still underperforming P8D8 overall and TTFT tail high.

Comparison: Original P8D4 with both affinity, graph cap 256 and memory fraction0.85 versus P-only affinity, cap64 and memory fraction0.90. Compare only P8D4 arms for gain; P8D8 baseline separately provides tradeoff.

Validation: Raw placement-answer-probe JSON independently checked both passed=true, real_acceptance=true, 16/16 known answers covering all P/D ranks. Both official scoring JSON, runtime env, per-run analysis/summary retained. Exact bundle qualifies at tested constrained deployment.

### Retained output and validation examples

- [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json)
- [002-placement-answer-probe.json](content/items/artifacts/002-placement-answer-probe.json)
- [003-summary.json](content/items/artifacts/003-summary.json)
- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-placement-answer-probe.json](content/items/artifacts/006-placement-answer-probe.json)
- [007-summary.json](content/items/artifacts/007-summary.json)
- [008-compare-p8d4.json](content/items/artifacts/008-compare-p8d4.json)
- [009-runtime.env](content/items/artifacts/009-runtime.env)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [009-runtime.env](content/items/artifacts/009-runtime.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL=${WIKI_PATH_001}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 42) |
| `WIKI_PATH_002` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_002}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 2) |
| `WIKI_PATH_003` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_003}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 8) |
| `WIKI_PATH_004` | `HF_HOME=${WIKI_PATH_004}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 28) |
| `WIKI_PATH_005` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_005}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 35) |
| `WIKI_PATH_006` | `UV_CONSTRAINT=${WIKI_PATH_006}` | [004-runtime.env](content/items/artifacts/004-runtime.env) (line 63) |
| `WIKI_PATH_007` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_007}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 2) |
| `WIKI_PATH_008` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_008}` | [009-runtime.env](content/items/artifacts/009-runtime.env) (line 8) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json)
- [002-placement-answer-probe.json](content/items/artifacts/002-placement-answer-probe.json)
- [003-summary.json](content/items/artifacts/003-summary.json)
- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-placement-answer-probe.json](content/items/artifacts/006-placement-answer-probe.json)
- [007-summary.json](content/items/artifacts/007-summary.json)
- [008-compare-p8d4.json](content/items/artifacts/008-compare-p8d4.json)
- [009-runtime.env](content/items/artifacts/009-runtime.env)
