# GLM-5.2 SGLang P8D4 decode KV headroom and prefill-only session pinning

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:load-balance` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-copy` `main_propose:e2e` `method:dpa` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Recover decode headroom in the constrained P8D4 layout.

## Run and environment

October 9 GLM-5.2 SGLang B4 historical recipe, MI355X P8D4 TP8/DP8 P, TP4/DP4 D, C80. Same physical node pair. This is a jointly tuned smaller-resource layout context, not a single-knob decomposition. The AgentX timing used simulated acceptance 3.61.

Original run identities: `b4-node-pair-d4-20261009T0632Z`, `b4-node-pair-d4-ponly-g64-m090-20261009T0848Z`.

## Results

Constrained 12-GPU P8D4 C80 instance recovered from 19,259 to 21,081 total tok/s/GPU (+9.5%) when switching from both-leg session pinning to P-only and increasing per-D-rank KV headroom from 2,111,808 to 2,378,624 tokens/rank (+12.6%) via graph batch cap 64 and mem fraction 0.90. TTFT p50 6.28→3.76 s, p90 57.23→45.79. D-hot/cold co-occurrence 52%→36%; still underperforming P8D8 overall and TTFT tail high.

Comparison: Original P8D4 with both affinity, graph cap 256 and memory fraction 0.85 versus P-only affinity, cap 64 and memory fraction 0.90. Compare only P8D4 arms for gain; P8D8 baseline separately provides tradeoff.

Validation: Raw placement-answer-probe JSON independently checked both passed=true, real_acceptance=true, 16/16 known answers covering all P/D ranks. Both official scoring JSON, runtime env, per-run analysis/summary retained. Exact bundle qualifies at tested constrained deployment.

### Retained output and validation examples

- [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json)
- [002-placement-answer-probe.json](content/items/artifacts/002-placement-answer-probe.json)
- [003-summary.json.gz](content/items/artifacts/003-summary.json.gz)
- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-placement-answer-probe.json](content/items/artifacts/006-placement-answer-probe.json)
- [007-summary.json.gz](content/items/artifacts/007-summary.json.gz)
- [008-compare-p8d4.json](content/items/artifacts/008-compare-p8d4.json)
- [009-runtime.env](content/items/artifacts/009-runtime.env)

## Reproduction

Use `gzip -dc` to inspect compressed payloads. Line numbers refer to the decompressed text.

Match the two C80 configurations by node pair. Verify P-only pinning, D graph batch cap 64 and memory fraction 0.90. Compare per-rank KV and hot/cold co-occurrence with TTFT.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [009-runtime.env](content/items/artifacts/009-runtime.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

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

The three changes were deployed together. The tail remained high and P8D8 still performed better.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc80.json](content/items/artifacts/001-agentx_conc80.json)
- [002-placement-answer-probe.json](content/items/artifacts/002-placement-answer-probe.json)
- [003-summary.json.gz](content/items/artifacts/003-summary.json.gz)
- [004-runtime.env](content/items/artifacts/004-runtime.env)
- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-placement-answer-probe.json](content/items/artifacts/006-placement-answer-probe.json)
- [007-summary.json.gz](content/items/artifacts/007-summary.json.gz)
- [008-compare-p8d4.json](content/items/artifacts/008-compare-p8d4.json)
- [009-runtime.env](content/items/artifacts/009-runtime.env)
