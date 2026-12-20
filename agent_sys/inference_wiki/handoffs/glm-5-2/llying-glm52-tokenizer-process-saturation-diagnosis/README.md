# GLM-5.2 tokenizer process saturation diagnosis

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cpu` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:dpa` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 14 historical GLM-5.2 SGLang v0.5.21 3P(TP4/DPA)+1D(TP8/DPA), MI355X, streaming interval1, C144/C176 closed-loop AgentX. Same-process CPU sampling using deltas across monotonic interval, role-level TTFT stage and output progress.

Original run identities: `t2a-best c144`, `t4d-tok4 c144`, `CPU sample_window diagnostic`.

## Results

A historical source initially labeled the C144–176 plateau decode GPU saturation. Process-level stage sampling showed decode TTFT34.4s while P arrival→completion5.9s and the single HTTP+TokenizerManager main process consumed101% of one CPU core; P processes used30–48%. With four decode tokenizer workers, total CPU106% at C144, maximum worker29%, decode TTFT2.9s and D running/rank8.0→10.3. Original C144 timing-only scores22,238→25,269 tok/s/GPU, but old draft initialization and warmup/restarts prevent a new serving rating here. Diagnostic scope is CPU/queue saturation and observed effective worker distribution.

Comparison: Correlate measured role-level queue/TTFT and CPU process utilization before attributing GPU-bound plateau. Inspect exact tokenizer worker count and real decoder transfer state. Compare observed load and per-process distribution around changed worker count. Source distinguishes separately aborted t4-tok4 from completed t4d-tok4.

Validation: Retained actual t2a-best and t4d-tok4 official metrics and command/engine-config evidence plus sampler and sample_window implementation. Exact CPU stage totals recorded in original result report; full raw sampler JSONL not tracked. Early r2 known-answer probes are documented but candidate arm lacks fully isolated native quality; only diagnostic output is retained.

### Retained output and validation examples

- [004-agentx_conc144.json](content/items/artifacts/004-agentx_conc144.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-agentx_conc144.json](content/items/artifacts/006-agentx_conc144.json)
- [007-engine_pace.txt](content/items/artifacts/007-engine_pace.txt)
- [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt)
- [009-round.env](content/items/artifacts/009-round.env)
- [010-RESULT.zh-CN.md](content/items/artifacts/010-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-sampler.py](content/items/artifacts/001-sampler.py)
- [002-sample_window.py](content/items/artifacts/002-sample_window.py)
- [003-stage-tok4.sh](content/items/artifacts/003-stage-tok4.sh)
- [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt)
- [009-round.env](content/items/artifacts/009-round.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 144 --benchmark-duration 3600 --stats-interval 30 --rand` | [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:28100 --endpoint /v1/chat/completions --endpoint-type chat --streaming --m` | [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:26613/metrics http://192.0.2.3:26869/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-sampler.py](content/items/artifacts/001-sampler.py)
- [002-sample_window.py](content/items/artifacts/002-sample_window.py)
- [003-stage-tok4.sh](content/items/artifacts/003-stage-tok4.sh)
- [004-agentx_conc144.json](content/items/artifacts/004-agentx_conc144.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-agentx_conc144.json](content/items/artifacts/006-agentx_conc144.json)
- [007-engine_pace.txt](content/items/artifacts/007-engine_pace.txt)
- [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt)
- [009-round.env](content/items/artifacts/009-round.env)
- [010-RESULT.zh-CN.md](content/items/artifacts/010-RESULT.zh-CN.md)
