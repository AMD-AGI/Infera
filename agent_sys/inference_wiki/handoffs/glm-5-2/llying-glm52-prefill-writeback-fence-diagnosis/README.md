# GLM-5.2 prefill writeback fence diagnosis

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cache` `bottleneck:cpu` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:analysis` `method:pp` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 27–29 SGLang v0.5.22 GLM-5.2 PP4 prefill, real C104 workload, original traces transformed to processed timing tables, E1 baseline and targeted observation. Scope is successful profiling/attribution output, not standalone tuning gain.

Original run identities: `llr37-v3 C104 trace`, `E1 4-rank trace 87 matched steps`, `beat-vs-evict 1029 reanalysis`.

## Results

Prefill trace PP0 only 54% GPU busy, PP1 52%; stable actual GPU compute per step but long inter-step gaps. CPU scheduler ~35% wall time in hipEventSynchronize inside write-back eviction; 79% of that waits for running forward to finish, not copy itself. Corrected overlap attribution used 40 circular-shift controls: beats overlapping eviction carried 94–95% of PP0 excess versus 76–77% chance mean, attribution 83–87%; previous random-time control was retracted. Four-stage timing sums showed per-stage idle may be caused by another PP stage, requiring exposed critical-path accounting.

Comparison: Join scheduler CPU call stacks, GPU active intervals and stage/beat timestamps; check actual step wall boundaries; test temporal overlap against circular-shift null with same event distribution; use multi-rank trace to distinguish local wait from pipeline propagation.

Validation: Retained exact derived trace timing tables, eviction correlation tables, analysis scripts and source description support numeric audit. Original bulky raw profiler trace file not included; declare observed processed outputs and scope. Original analysis corrected itself after richer controls.

### Retained output and validation examples

- [001-beat-vs-evict-c104-1027T2133.txt](content/items/artifacts/001-beat-vs-evict-c104-1027T2133.txt)
- [002-beat-vs-evict-c104-1028T0204.txt](content/items/artifacts/002-beat-vs-evict-c104-1028T0204.txt)
- [003-evict-breakdown.txt](content/items/artifacts/003-evict-breakdown.txt)
- [004-trace-evict-check.txt](content/items/artifacts/004-trace-evict-check.txt)
- [005-pp-critical.txt](content/items/artifacts/005-pp-critical.txt)
- [006-pp-hops.txt](content/items/artifacts/006-pp-hops.txt)
- [007-fwd-waits-pp0.txt](content/items/artifacts/007-fwd-waits-pp0.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [008-beat_vs_evict.py](content/items/artifacts/008-beat_vs_evict.py)
- [009-copy_wait_blocker.py](content/items/artifacts/009-copy_wait_blocker.py)
- [010-analyze_trace4_1028.sh](content/items/artifacts/010-analyze_trace4_1028.sh)
- [011-beat_usage_window.py](content/items/artifacts/011-beat_usage_window.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `S=${WIKI_PATH_001}` | [010-analyze_trace4_1028.sh](content/items/artifacts/010-analyze_trace4_1028.sh) (line 7) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-beat-vs-evict-c104-1027T2133.txt](content/items/artifacts/001-beat-vs-evict-c104-1027T2133.txt)
- [002-beat-vs-evict-c104-1028T0204.txt](content/items/artifacts/002-beat-vs-evict-c104-1028T0204.txt)
- [003-evict-breakdown.txt](content/items/artifacts/003-evict-breakdown.txt)
- [004-trace-evict-check.txt](content/items/artifacts/004-trace-evict-check.txt)
- [005-pp-critical.txt](content/items/artifacts/005-pp-critical.txt)
- [006-pp-hops.txt](content/items/artifacts/006-pp-hops.txt)
- [007-fwd-waits-pp0.txt](content/items/artifacts/007-fwd-waits-pp0.txt)
- [008-beat_vs_evict.py](content/items/artifacts/008-beat_vs_evict.py)
- [009-copy_wait_blocker.py](content/items/artifacts/009-copy_wait_blocker.py)
- [010-analyze_trace4_1028.sh](content/items/artifacts/010-analyze_trace4_1028.sh)
- [011-beat_usage_window.py](content/items/artifacts/011-beat_usage_window.py)
- [012-README.zh-CN.md](content/items/artifacts/012-README.zh-CN.md)
- [013-README.zh-CN.md](content/items/artifacts/013-README.zh-CN.md)
- [014-README.zh-CN.md](content/items/artifacts/014-README.zh-CN.md)
