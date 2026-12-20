# GLM-5.2 vLLM router nofile limit

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:correctness` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:router` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

Infera Python router and vLLM v0.34 ROCm GLM-5.2 P4D4 C104, 1.25 TB CPU KV tier; Nov18. Exact tested deployment workaround, FD resource stability rather than speed.

Original run identities: `s7-abort`, `s7b`.

## Results

Actual router gzip logs: 2,048 `Too many open files` (Errno24) in s7 warmup with old soft limit1024; 0 in s7b after docker ulimit increase, s7b completes 1800s at30,091 tok/s/GPU (4593/5 requests). Source reports FD peak1190, later1150–1470, exceeding old limit; route prefill-leg-failure messages seven in s7-abort, zero in s7b.

Comparison: s7 and s7b same 1.25 TB recipe, s7 fails at 18 minutes of warmup with 2,048 errno24; s7b run after changing router container nofile limit. Other resource changes are not a claim of throughput improvement.

Validation: Original s7b score and actual router log, source describes stable completed run without FD cap failure; earlier model gate on underlying vLLM GLM configuration. OS FD limit is non-numerical. Independent raw log count verified from gzip. The proposed standalone Infera U14 PR (#248) was unit-tested only, so scope action to actual deployment workaround.

### Retained output and validation examples

- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh)
- [005-pd2_drive.sh](content/items/artifacts/005-pd2_drive.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 1) |
| `WIKI_PATH_003` | `R=${R:-${WIKI_PATH_003}}` | [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh) (line 13) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Original FD sampling file router-fds.log not committed as standalone; source measured peak and actual router log counts retained. Do not expose the complete failed s7 run in public Handoff: use minimal count summary/hash as necessary baseline control.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc104.json](content/items/artifacts/001-agentx_conc104.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [004-pd1_up.sh](content/items/artifacts/004-pd1_up.sh)
- [005-pd2_drive.sh](content/items/artifacts/005-pd2_drive.sh)
