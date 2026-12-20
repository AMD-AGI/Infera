# GLM-5.2 prefill seeds draft kv

**Tags** `agent_sys_type:handoff` `arch:mtp` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:top-k` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 21 SGLang v0.5.21 GLM-5.2 2P1D MI355X. Only P gains EAGLE/NextN flags in a5; source separately documents PP4 changes for other comparisons. Profile reads real executed path; AgentX score used simulated acceptance.

Original run identities: `a4-spf`, `a4-spf2`, `a5-pmtp`, `a5-pmtp2`.

## Results

Enabling the same prefill EAGLE flags eliminated the cold missing-draft-KV behavior on the controlled a5-pmtp comparison: cold k_scatter 887–3188 us/call across ranks fell to 19–24 us, next round 16–25 us; equal busiest-rank 6 decode requests 48.7→36.5 ms/step. Historical C176 score cold→corrected 33,793→34,582 but the earlier hot run was invalid because draft KV read uninitialized/stale state; do not treat it as a qualified throughput comparator. Prefill cost +~4.6 GB/GPU and ~3% component burden.

Comparison: Cold versus warm baseline and cold a5 with prefill MTP seeded. Compare same busiest-rank batch; check next round no drift and actual draft-KV transfer. The prior hot broken baseline is a mechanism control only.

Validation: Retained exact a5 configuration, original benchmark command/export, k_scatter trace tally and engine pace. Source records 192 8K transfer smoke and profile validation; correctness of complete later recipes with seeded draft KV is independently demonstrated by graph-fix and PTPC gates. The measured cold-path kernel/compatibility recovery is admitted, not a historical invalid E2E gain.

### Retained output and validation examples

- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [003-agentx_conc176.json](content/items/artifacts/003-agentx_conc176.json)
- [004-profile_export_aiperf.json](content/items/artifacts/004-profile_export_aiperf.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-breakdown.txt](content/items/artifacts/006-breakdown.txt)
- [007-kscatter_calls.txt](content/items/artifacts/007-kscatter_calls.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-stage-b6-spf-pmtp.sh](content/items/artifacts/001-stage-b6-spf-pmtp.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:28100 --endpoint /v1/chat/completions --endpoint-type chat --streaming --m` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_002} --concurrency 176 --benchmark-duration 3600 --stats-interval 30 --rand` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:26357/metrics http://192.0.2.2:26613/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-stage-b6-spf-pmtp.sh](content/items/artifacts/001-stage-b6-spf-pmtp.sh)
- [002-benchmark_command.txt](content/items/artifacts/002-benchmark_command.txt)
- [003-agentx_conc176.json](content/items/artifacts/003-agentx_conc176.json)
- [004-profile_export_aiperf.json](content/items/artifacts/004-profile_export_aiperf.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-breakdown.txt](content/items/artifacts/006-breakdown.txt)
- [007-kscatter_calls.txt](content/items/artifacts/007-kscatter_calls.txt)
