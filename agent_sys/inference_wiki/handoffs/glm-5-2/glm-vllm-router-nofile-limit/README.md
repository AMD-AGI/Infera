# GLM-5.2 vLLM router file-descriptor limit through warmup

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:correctness` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify that file descriptor headroom is sufficient through warmup.

## Run and environment

Infera Python router and vLLM v0.34 ROCm GLM-5.2 P4D4 C104, 1.25 TB CPU KV tier; Nov 18. Exact tested deployment workaround, FD resource stability rather than speed. The AgentX timing used simulated acceptance 2.99.

Original run identities: `s7-abort`, `s7b`.

## Results

Actual router gzip logs: 2,048 `Too many open files` (Errno 24) in s7 warmup with old soft limit 1024; 0 in s7b after docker ulimit increase, s7b completes 1800s at 30,091 tok/s/GPU (4593/5 requests). Source reports FD peak 1190, later 1150–1470, exceeding old limit; route prefill-leg-failure messages seven in s7-abort, zero in s7b.

Comparison: s7 and s7b same 1.25 TB recipe, s7 fails at 18 minutes of warmup with 2,048 errno 24; s7b run after changing router container nofile limit. Other resource changes are not a claim of throughput improvement.

Validation: Original s7b score and actual router log, source describes stable completed run without FD cap failure; earlier model gate on underlying vLLM GLM configuration. OS FD limit is non-numerical. The Errno 24 and prefill-leg-failure counts were recounted from both router gzip logs, s7-abort and s7b, which are retained at source with digests in the Handoff's SOURCE.json; the source narrative reports four requests receiving 502. The proposed standalone Infera U14 PR (#248) was unit-tested only, so scope action to actual deployment workaround.

### Retained output and validation examples

- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)

## Reproduction

Check the router’s effective soft limit and peak descriptors around the C104 ramp. Compare the retained Errno 24 counts for s7 and s7b, then confirm the successful scoring window.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh)
- [005-pd2_drive.sh](content/items/artifacts/005-pd2_drive.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `export MODEL=${MODEL:-${WIKI_PATH_001}}` | [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh) (line 18) |
| `WIKI_PATH_002` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_003` | `R=${R:-${WIKI_PATH_003}}` | [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh) (line 13) |

## Limitations

The 1,024 limit was below the recorded peak. A successful launch alone does not exercise the busy connection set.

The standalone router-fds.log is absent. The source report records the peak and the observed error counts.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh)
- [005-pd2_drive.sh](content/items/artifacts/005-pd2_drive.sh)
