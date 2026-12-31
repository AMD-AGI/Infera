# GLM-5.2 vLLM Mooncake RDMA notifications disabled for P8D8 cross-node startup

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `bottleneck:kv-transfer` `deployment:cross-node` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Verify that separating notification traffic restores cross-node startup.

## Run and environment

GLM-5.2 vLLM P8D8 across two MI355X nodes, PP8/DP8 C208, vLLM Mooncake connector using separate ZMQ notifications, Nov 18–19.

Original run identities: `p8d8-a-control-smoke`, `p8d8-b-nonotify`.

## Results

After disabling `MC_RDMA_NOTIFY_ENABLED=0` on both P8/D8 sides, cold 60k smoke passed and all 2,302 warmup requests completed with 0 errors. Single-process cross-node network check 30.0 GB/s default vs 29.8 GB/s notify-off, contents correct. External job termination occurred ~8.5 minutes into scoring, so no valid score.

Comparison: Affected multiworker initialization with notify enabled, then identical matching P8D8 layout with notify disabled. Single-process transfer remains functional, suggests scale-specific resource problem; exact failing allocation step not established.

Validation: Successful cold 60k smoke and full warmup zero errors; actual `smoke.out`, deployment command snapshots and phase log retained. Scope recovery of working cross-node transfer/start, no throughput gain claim.

### Retained output and validation examples

- [001-agentx-phases.txt](content/items/artifacts/001-agentx-phases.txt)
- [002-c208-v3comm-dplb-dutil093-nonotify-3600.env](content/items/artifacts/002-c208-v3comm-dplb-dutil093-nonotify-3600.env)
- [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd)
- [004-engine-prefill.cmd](content/items/artifacts/004-engine-prefill.cmd)
- [005-smoke.out](content/items/artifacts/005-smoke.out)
- [006-sacct.txt](content/items/artifacts/006-sacct.txt)

## Reproduction

Check that this connector sends notifications through ZMQ. Disable RDMA notifications on both legs. Recheck single-process data integrity, the cold 60k request and all 2,302 warmup requests.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. Supply the allocation, working directory, partition, account, QoS and output path at submission. Replace placeholders before submitting the batch file.

### Retained execution inputs

- [002-c208-v3comm-dplb-dutil093-nonotify-3600.env](content/items/artifacts/002-c208-v3comm-dplb-dutil093-nonotify-3600.env)
- [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd)
- [004-engine-prefill.cmd](content/items/artifacts/004-engine-prefill.cmd)
- [007-mc_xnode.py](content/items/artifacts/007-mc_xnode.py)
- [008-mc_xnode.sh](content/items/artifacts/008-mc_xnode.sh) (engine image: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md))
- [009-p8d8_once.sbatch](content/items/artifacts/009-p8d8_once.sbatch)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ertise-host 192.0.2.1 --no-enable-kv-events --kv-events off --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [003-engine-decode.cmd](content/items/artifacts/003-engine-decode.cmd) (line 1) |
| `WIKI_PATH_002` | `R=${R:-${WIKI_PATH_002}}` | [008-mc_xnode.sh](content/items/artifacts/008-mc_xnode.sh) (line 5) |

## Limitations

The scoring window ended early. This test covers initialization and warmup only. A connector using RDMA for notifications needs separate verification.

The job ended during scoring. Smoke and warmup outputs survive.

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
