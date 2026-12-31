# GLM-5.2 SGLang scratch reclaim after warmup out-of-resources aborts

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify recovery from a scratch allocation failure at low KV occupancy.

## Run and environment

October 15–16 GLM-5.2 aggregated SGLang v0.5.21 on MI355X, TP4/DPA, affected ROCr runtime, a7c coord/2k chunk/0.85 memory fraction, closed-loop AgentX C64. The AgentX timing used simulated acceptance 3.61.

Original run identities: `a7`, `a7b`, `a7c-coord-ck2k-m085-nsr0`.

## Results

After a7/a7b aborted during C64 warmup with HSA_STATUS_ERROR_OUT_OF_RESOURCES despite low KV occupancy, a7c with HSA_NO_SCRATCH_RECLAIM=0 ran the full window without error. Surviving scoring summary reports 27,607 tok/s/GPU, 2,949 completed requests. Recovery qualification is runtime stability, not performance superiority.

Comparison: a7/a7b with no scratch reclaim during startup and warmup versus a7c with reclaim enabled. Source says suspected scratch exhaustion; changing other runtime knobs should be controlled for fresh reproduction.

Validation: Retained exact a7c configuration, benchmark command, original profile export, runtime env and summary/memory snapshots, plus source account of successful scored round; 32/32 probe under prior background load documented. No claim of root cause proven or E2E improvement.

### Retained output and validation examples

- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-mem.before.txt](content/items/artifacts/009-mem.before.txt)
- [010-mem.after.txt](content/items/artifacts/010-mem.after.txt)
- [011-round.env](content/items/artifacts/011-round.env)

## Reproduction

Match the aggregated TP4/DPA recipe, 2k chunk and memory fraction. Verify the active scratch-reclaim flag and inspect the entire C64 window for HSA resource errors.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-round.a7.sh](content/items/artifacts/001-round.a7.sh)
- [002-round.a7b.sh](content/items/artifacts/002-round.a7b.sh)
- [003-round.a7c.sh](content/items/artifacts/003-round.a7c.sh)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [011-round.env](content/items/artifacts/011-round.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2820` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_002} --concurrency 64 --benchmark-duration 3600 --stats-interval 30 --ran` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |

## Limitations

This recovery applies to the affected runtime. The completed score is not a comparison with the aborted warmups.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-round.a7.sh](content/items/artifacts/001-round.a7.sh)
- [002-round.a7b.sh](content/items/artifacts/002-round.a7b.sh)
- [003-round.a7c.sh](content/items/artifacts/003-round.a7c.sh)
- [004-a7b.steps](content/items/artifacts/004-a7b.steps)
- [005-a7c.steps](content/items/artifacts/005-a7c.steps)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-mem.before.txt](content/items/artifacts/009-mem.before.txt)
- [010-mem.after.txt](content/items/artifacts/010-mem.after.txt)
- [011-round.env](content/items/artifacts/011-round.env)
