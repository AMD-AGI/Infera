# GLM-5.2 vLLM prefill CPU KV tier expansion and recomputation

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure recomputation when expanding the prefill CPU tier.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 PP4 P CPU tier, C104 1800 s, Nov 17–18. Host tier values are decimal bytes. Exclude later m10 1.9 TB over historical per-role evaluation cap; the 1.25 TB case is the source’s within-budget setting. The AgentX timing used simulated acceptance 2.99.

Original run identities: `s4`, `s7b`.

## Results

Prefill host tier 1.00→1.25 TB (+25% configured capacity); measured five-minute freshly computed fraction 0.08–0.15→0.04–0.08. Full score 26,540.867→30,091.178 (+13.4%) and request rate 2.272→2.511 are sequential bundled operating points. Benefit directly observed is reduced recomputation under the larger tier; throughput causality is unisolated.

Comparison: s4 and s7b both valid full runs with original comparable workload; s7b additionally increased nofile limit after s7 aborted. Both actual tier amounts recorded in engine-config.env and measured compute share. No clean isolated or repeated full-score pair.

Validation: Source applied same v0.34 connector model gate and non-numerical tier size increase, target full runs complete with 4,146/3 and 4,593/5 completed/dropped. Same 1.25 TB tier later independently exercised in b1 real gate with CPU-tier writes, smoke 6/6 GSM8K 197/200 needle 32/32 long 31/32. Functional gate is broader deployment, no independent isolated 1.25TB vs 1TB real-acceptance test.

## Reproduction

Compare s4 with s7b at C104. Use decimal bytes to verify the actual host budget, then compare the five-minute freshly computed fraction on matching intervals.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `erial-caa-off1t-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_001} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_002` | `export MODEL=${MODEL:-${WIKI_PATH_002}}` | [009-pd1_up.sh](content/items/artifacts/009-pd1_up.sh) (line 18) |
| `WIKI_PATH_003` | `${WIKI_PATH_003} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2830` | [005-replay-command.txt](content/items/artifacts/005-replay-command.txt) (line 1) |
| `WIKI_PATH_004` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_004} --public-dataset semianalysis_cc_traces_weka_062126` | [005-replay-command.txt](content/items/artifacts/005-replay-command.txt) (line 1) |
| `WIKI_PATH_005` | `R=${R:-${WIKI_PATH_005}}` | [009-pd1_up.sh](content/items/artifacts/009-pd1_up.sh) (line 13) |

## Limitations

Other operating conditions changed. The larger 1.9 TB case exceeded the historical evaluation cap.

No isolated host-tier-only model or throughput comparison survives.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [003-agentx_conc104.json](content/items/artifacts/003-agentx_conc104.json)
- [004-hit_timeline.txt](content/items/artifacts/004-hit_timeline.txt)
- [005-replay-command.txt](content/items/artifacts/005-replay-command.txt)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-agentx_conc104.json](content/items/artifacts/007-agentx_conc104.json)
- [008-hit_timeline.txt](content/items/artifacts/008-hit_timeline.txt)
- [009-pd1_up.sh](content/items/artifacts/009-pd1_up.sh)
- [glm-vllm-gem-vmm-device-copy/008-summary.txt](../glm-vllm-gem-vmm-device-copy/content/items/artifacts/008-summary.txt)
- [glm-vllm-gem-vmm-device-copy/011-longctx.out](../glm-vllm-gem-vmm-device-copy/content/items/artifacts/011-longctx.out)
