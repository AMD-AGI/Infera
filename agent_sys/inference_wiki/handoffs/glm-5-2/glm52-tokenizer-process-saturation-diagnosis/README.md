# GLM-5.2 SGLang tokenizer process CPU saturation diagnosis

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cpu` `engine:sglang` `evidence:historical` `goal:max-tput` `goal:reduce-tpot` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:dpa` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Distinguish a saturated tokenizer process from a decode GPU limit.

## Run and environment

October 14 historical GLM-5.2 SGLang v0.5.21 3P(TP4/DPA)+1D(TP8/DPA), MI355X, streaming interval 1, C144/C176 closed-loop AgentX. Same-process CPU sampling using deltas across monotonic interval, role-level TTFT stage and output progress. This stack used simulated acceptance 3.61 and lacked the prefill MTP seed. Restarts and first-run warmup affect the historical scores.

Original run identities: `t2a-best c144`, `t4d-tok4 c144`, `CPU sample_window diagnostic`, `single-worker C176 sampler`, `four-worker C176 sampler`.

## Results

At C176 the single HTTP and TokenizerManager process used 101% of a core. Four tokenizer workers at the same concurrency used 125% in total and at most 36% each. The single-process C176 sampler measured 5.9 s for P arrival to completion and 34.4 s D TTFT. The corresponding four-worker values of 3.1 s and 2.9 s were measured at C144, a different load. Separately at C144, four workers used 106% in total, 29% at most per worker. D running requests per rank rose from 8.0 to 10.3 and the timing-only score changed from 22,238 to 25,269 tok/s/GPU.

Comparison: Correlate measured role-level queue/TTFT and CPU process utilization before attributing GPU-bound plateau. Inspect exact tokenizer worker count and real decoder transfer state. Compare observed load and per-process distribution around changed worker count. Source distinguishes separately aborted t4-tok4 from completed t4d-tok4.

Validation: Retained actual t2a-best and t4d-tok4 official metrics and command/engine-config evidence plus sampler and sample_window implementation. Exact CPU stage totals recorded in original result report; full raw sampler JSONL not tracked. Early r2 known-answer probes are documented but candidate arm lacks fully isolated native quality; only diagnostic output is retained.

### Retained output and validation examples

- [004-agentx_conc144.json](content/items/artifacts/004-agentx_conc144.json)
- [005-engine_pace.txt](content/items/artifacts/005-engine_pace.txt)
- [006-agentx_conc144.json](content/items/artifacts/006-agentx_conc144.json)
- [007-engine_pace.txt](content/items/artifacts/007-engine_pace.txt)
- [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt)
- [009-round.env](content/items/artifacts/009-round.env)
- [010-RESULT.md](content/items/artifacts/010-RESULT.md)

## Reproduction

Measure CPU deltas over the same monotonic interval for each role. At C176 compare the main process to the four-worker case. Match D TTFT against P completion time and D running requests.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-sampler.py](content/items/artifacts/001-sampler.py)
- [002-sample_window.py](content/items/artifacts/002-sample_window.py)
- [003-stage-tok4.sh](content/items/artifacts/003-stage-tok4.sh)
- [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt)
- [009-round.env](content/items/artifacts/009-round.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"model": "${WIKI_PATH_001}",` | [004-agentx_conc144.json](content/items/artifacts/004-agentx_conc144.json) (line 6) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2810` | [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:26613/metrics http://192.0.2.3:26869/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [008-benchmark_command.txt](content/items/artifacts/008-benchmark_command.txt) (line 1) |

## Limitations

Old draft initialization and warmup restarts confounded score attribution. The process-level observations are the useful control.

The original experiment records never tracked the raw sampler JSONL streams of these runs. The per-process CPU figures are the totals recorded in the original result report ([010-RESULT.md](content/items/artifacts/010-RESULT.md)); the retained sampler and `sample_window` code reproduce the method, not the original samples.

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
- [010-RESULT.md](content/items/artifacts/010-RESULT.md)
