# GLM-5.2 SGLang-main actual gpu span analysis

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:communication` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:profiling` `model:glm-5-2` `moe:routed` `role:diagnostic` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 source SGLang-main December5 original raw Chrome traces, P PP0 and D DP0; early/warmup boundaries determined by source capture timing. Projected events include original relative timestamps/durations, stream/category and source event index.

Original run identities: `B0bestix-prefill-20261205-PP0`, `R-decode-20261205-DP0`.

## Results

Actual prefill PP0 warmup contiguous burst:421.231 ms span, summed event durations468.370 ms, union420.901 ms; communication union152.727 ms, exclusive106.257 ms and overlap46.470 ms. Actual early decode R DP0 verify-marker interval16.821 ms, sum16.607 ms, union16.599 ms, 1728 events. Source correction D63 establishes capture phase; these projections validate measurement arithmetic and observed path, not steady-state bottlenecks.

Comparison: No end-to-end comparison. PP0 300us-gap contiguous burst index10; decode target verify marker indexes1→2. Exclusive category span computed via union(all)-union(other), not causal critical path.

Validation: Original trace source immutable Git blob and SHA256; all selected actual event intervals projected and arithmetic recomputed. Full trace completeness reports unmatched correlations (33/18503 P,42/8048 R), so do not assert complete trace; later D64 raw missing.

### Replayed original device intervals


The actual PP0 warmup burst contains 1,230 device events over 421.231 ms. Summed event spans are 468.370 ms, device union 420.901 ms, idle 0.330 ms and communication-only elapsed 106.257 ms. The early decode DP0 verify interval contains 1,728 events over 16.821 ms with device union 16.599 ms and communication-only elapsed 1.161 ms. The replay closes the exclusive attribution to both windows. Source D63 identifies both captures as warmup/early-load evidence. The measured scope is span arithmetic and the active traced path.

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-trace_validate.py](content/items/artifacts/003-trace_validate.py)
- [004-step_breakdown.py](content/items/artifacts/004-step_breakdown.py)
- [005-split_steps.py](content/items/artifacts/005-split_steps.py)

### CPU span replay


From this Handoff directory, run `sh content/replay/replay.sh`. Each sample has its original source selection, classified event intervals, configuration and independently calculated reference. The portable `profile_spans.py` utility replays the actual intervals.

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-1796479663.114434-TP-0-PP-0.trace.json.gz](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.gz)
- [002-1796452249.3710055-TP-0-DP-0.trace.json.gz](content/items/artifacts/002-1796452249.3710055-TP-0-DP-0.trace.json.gz)
- [003-trace_validate.py](content/items/artifacts/003-trace_validate.py)
- [004-step_breakdown.py](content/items/artifacts/004-step_breakdown.py)
- [005-split_steps.py](content/items/artifacts/005-split_steps.py)
- [006-B0-decode-20261205.analysis.txt](content/items/artifacts/006-B0-decode-20261205.analysis.txt)
- [007-RUNLOG.zh-CN.md](content/items/artifacts/007-RUNLOG.zh-CN.md)
- [Actual trace interval replay](content/replay/replay.sh)
- [actual-early-decode-dp0-verify-step-observations](content/replay/actual-early-decode-dp0-verify-step-observations.json)
- [actual-warmup-prefill-pp0-gpu-burst-observations](content/replay/actual-warmup-prefill-pp0-gpu-burst-observations.json)
