# GLM-5.2 vLLM mooncake notify qp workaround

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `bottleneck:kv-transfer` `deployment:cross-node` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM P8D8 across two MI355X nodes, PP8/DP8 C208, vLLM Mooncake connector using separate ZMQ notifications, Nov18–19.

Original run identities: `p8d8-a-control-smoke`, `p8d8-b-nonotify`.

## Results

After disabling `MC_RDMA_NOTIFY_ENABLED=0` on both P8/D8 sides, cold60k smoke passed and all 2,302 warmup requests completed with 0 errors. Single-process cross-node network check 30.0 GB/s default vs29.8 GB/s notify-off, contents correct. External job termination occurred ~8.5 minutes into scoring, so no valid score.

Comparison: Affected multiworker initialization with notify enabled, then identical matching P8D8 layout with notify disabled. Single-process transfer remains functional, suggests scale-specific resource problem; exact failing allocation step not established.

Validation: Successful cold60k smoke and full warmup zero errors; actual `smoke.out`, deployment command snapshots and phase log retained. Scope recovery of working cross-node transfer/start, no throughput gain claim.

### Retained output and validation examples

- [001-agentx-phases.txt](content/items/artifacts/001-agentx-phases.txt)
- [002-c208-v3comm-dplb-dutil093-nonotify-3600.env](content/items/artifacts/002-c208-v3comm-dplb-dutil093-nonotify-3600.env)
- [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd)
- [004-engine-prefill.cmd](content/items/artifacts/004-engine-prefill.cmd)
- [005-smoke.out](content/items/artifacts/005-smoke.out)
- [006-sacct.txt](content/items/artifacts/006-sacct.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-c208-v3comm-dplb-dutil093-nonotify-3600.env](content/items/artifacts/002-c208-v3comm-dplb-dutil093-nonotify-3600.env)
- [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd)
- [004-engine-prefill.cmd](content/items/artifacts/004-engine-prefill.cmd)
- [007-mc_xnode.py](content/items/artifacts/007-mc_xnode.py)
- [008-mc_xnode.sh](content/items/artifacts/008-mc_xnode.sh)
- [009-p8d8_once.sbatch](content/items/artifacts/009-p8d8_once.sbatch)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ertise-host 192.0.2.1 --no-enable-kv-events --kv-events off --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd) (line 1) |
| `WIKI_PATH_002` | `R=${R:-${WIKI_PATH_002}}` | [008-mc_xnode.sh](content/items/artifacts/008-mc_xnode.sh) (line 5) |
| `WIKI_PATH_003` | `#SBATCH -o ${WIKI_PATH_003}` | [009-p8d8_once.sbatch](content/items/artifacts/009-p8d8_once.sbatch) (line 11) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- No valid scored full run; retain successful smoke/warmup output and known external termination only. Historical SGLang separate KV49 experiments handled by historical source reviewer.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx-phases.txt](content/items/artifacts/001-agentx-phases.txt)
- [002-c208-v3comm-dplb-dutil093-nonotify-3600.env](content/items/artifacts/002-c208-v3comm-dplb-dutil093-nonotify-3600.env)
- [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd)
- [004-engine-prefill.cmd](content/items/artifacts/004-engine-prefill.cmd)
- [005-smoke.out](content/items/artifacts/005-smoke.out)
- [006-sacct.txt](content/items/artifacts/006-sacct.txt)
- [007-mc_xnode.py](content/items/artifacts/007-mc_xnode.py)
- [008-mc_xnode.sh](content/items/artifacts/008-mc_xnode.sh)
- [009-p8d8_once.sbatch](content/items/artifacts/009-p8d8_once.sbatch)
