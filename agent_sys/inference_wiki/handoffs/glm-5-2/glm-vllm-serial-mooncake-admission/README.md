# GLM-5.2 vLLM ordered PD dispatch under cache-aware prefill admission

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kv-transfer` `bottleneck:stability` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify ordered dispatch under cache-aware prefill admission.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4, cache-aware prefill scheduling, vLLM Mooncake, Nov 17–19 2026. Serial setting adopted for Python and later Rust router. The AgentX timing used simulated acceptance 2.99.

Original run identities: `s2b`, `s4`, `s10`, `s13`, `J3`.

## Results

Concurrent two-leg dispatch with cache-aware prefill admission stalled s2b: 0 running, 76 queued, 99.7% P KV, zero prompt throughput and client responses frozen >1 min. s4 and subsequent series used ordered dispatch plus admission 128/0 with no repeat of that stall; s10 36,265, s13 42,724 and J3 43,269 total tok/s/GPU completed. This is an observed stability result with a bundle of controls and tested dispatch semantics, not an isolated throughput gain.

Comparison: Failed s2b concurrent dispatch vs stable s4 ordered dispatch with same cache-aware policy family, while s4 also changed copy descriptor cap and API-server count. Later s10 Rust serial path and J3 stable. No isolated device-level measurement of the hypothesized circular wait.

Validation: Source U16 functional CI 3055 Python and 370 Rust tests vs baselines 3054 and 369. New Rust test checks decode is never posted before prefill reply and never after failed prefill; Python checks topology/transfer IDs. J3 score and health retained, s9 smoke and s4 score retained. Adopted in successful full deployments with independently tested real model acceptance.

## Reproduction

Check the s2b stall counters, then verify dispatch order and the 128/0 admission settings in the completed s4 and later runs. Track P running, queued work, KV occupancy and response progress through the ramp.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `export MODEL=${MODEL:-${WIKI_PATH_001}}` | [007-pd1_up.sh](content/items/artifacts/007-pd1_up.sh) (line 18) |
| `WIKI_PATH_002` | `erial-caa-off1t-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [003-engine-config.env](content/items/artifacts/003-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_003` | `${WIKI_PATH_003} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2830` | [004-replay-command.txt](content/items/artifacts/004-replay-command.txt) (line 1) |
| `WIKI_PATH_004` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_004} --public-dataset semianalysis_cc_traces_weka_062126` | [004-replay-command.txt](content/items/artifacts/004-replay-command.txt) (line 1) |
| `WIKI_PATH_005` | `R=${R:-${WIKI_PATH_005}}` | [007-pd1_up.sh](content/items/artifacts/007-pd1_up.sh) (line 13) |

## Limitations

Several safeguards changed together. The distinct router and host-tier stacks are not matched score controls.

Original s2b full raw failing run not tracked; source report gives exact observed stall. Successful s4, s10 and J3 artifacts and tested U16 semantics survive.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-agentx_conc104.json](content/items/artifacts/002-agentx_conc104.json)
- [003-engine-config.env](content/items/artifacts/003-engine-config.env)
- [004-replay-command.txt](content/items/artifacts/004-replay-command.txt)
- [glm-vllm-router-tokenization-rca/008-agentx_conc104.json](../glm-vllm-router-tokenization-rca/content/items/artifacts/008-agentx_conc104.json)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-pd1_up.sh](content/items/artifacts/007-pd1_up.sh)
- [009-engine-config.env](content/items/artifacts/009-engine-config.env)
- [010-agentx_conc104.json](content/items/artifacts/010-agentx_conc104.json)
- [glm-vllm-exact-size-host-pinning/005-pr-checks.txt](../glm-vllm-exact-size-host-pinning/content/items/artifacts/005-pr-checks.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [glm-vllm-exact-size-host-pinning/006-summary.txt](../glm-vllm-exact-size-host-pinning/content/items/artifacts/006-summary.txt)
