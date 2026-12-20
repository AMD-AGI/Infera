# GLM-5.2 runtime scratch reclaim recovery

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 15–16 GLM-5.2 aggregated SGLang v0.5.21 on MI355X, TP4/DPA, affected ROCr runtime, a7c coord/2k chunk/0.85 memory fraction, closed-loop AgentX C64.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-round.a7.sh](content/items/artifacts/001-round.a7.sh)
- [002-round.a7b.sh](content/items/artifacts/002-round.a7b.sh)
- [003-round.a7c.sh](content/items/artifacts/003-round.a7c.sh)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [011-round.env](content/items/artifacts/011-round.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:28200 --endpoint /v1/chat/completions --endpoint-type chat --streaming --m` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_002} --concurrency 64 --benchmark-duration 3600 --stats-interval 30 --rando` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
