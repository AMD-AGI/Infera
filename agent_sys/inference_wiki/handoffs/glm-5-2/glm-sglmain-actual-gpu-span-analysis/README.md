# GLM-5.2 SGLang-main GPU active spans and exclusive communication from traces

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:communication` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Recompute active GPU spans and exclusive communication on two original captures.

## Run and environment

GLM-5.2 source SGLang-main December 5 original raw Chrome traces, P PP0 and D DP0; early/warmup boundaries determined by source capture timing. Projected events include original relative timestamps/durations, stream/category and source event index.

Original run identities: `B0bestix-prefill-20261205-PP0`, `R-decode-20261205-DP0`.

## Results

Actual prefill PP0 warmup contiguous burst:421.231 ms span, summed event durations 468.370 ms, union 420.901 ms; communication union 152.727 ms, exclusive 106.257 ms and overlap 46.470 ms. Actual early decode R DP0 verify-marker interval 16.821 ms, sum 16.607 ms, union 16.599 ms, 1728 events. Source correction D63 establishes capture phase; these projections validate measurement arithmetic and observed path, not steady-state bottlenecks.

Comparison: No end-to-end comparison. PP0 300us-gap contiguous burst index 10; decode target verify marker indexes 1→2. Exclusive category span computed via union(all)-union(other), not causal critical path.

Validation: Original trace source immutable Git blob and SHA256; all selected actual event intervals projected and arithmetic recomputed. Full trace completeness reports unmatched correlations (33/18503 P,42/8048 R), so do not assert complete trace; later D64 raw missing.

### Replayed original device intervals


The actual PP0 warmup burst contains 1,230 device events over 421.231 ms. Summed event spans are 468.370 ms, device union 420.901 ms, idle 0.330 ms and communication-only elapsed 106.257 ms. The early decode DP0 verify interval contains 1,728 events over 16.821 ms with device union 16.599 ms and communication-only elapsed 1.161 ms. The replay closes the exclusive attribution to both windows. Source D63 identifies both captures as warmup/early-load evidence. The measured scope is span arithmetic and the active traced path.

## Reproduction

Each numbered set represents one logical stream. Concatenate the gzip members in numeric order before parsing. For example, from this directory run `gzip -dc content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part*.gz` to stream the first set to stdout. [SOURCE.json](SOURCE.json) records the ordered paths, compressed member digests and SHA-256 of the unpacked projection.

Run the replay below on the prefill PP0 burst and decode DP0 verify markers. Compare the event count, summed duration, device union, idle time, per-category sum and union, and communication-only time with each sample's `-reference.json`; `agent_sys/tests/tools/test_inference_wiki_gpu_span_reference.py` checks that they agree. Do not compare the exclusive values of the other categories. The reference's exposed-only span of compute, host-kv-copy and memory-copy is the union of all categories minus the union of the others, while `profile_spans.py` assigns each elementary interval to one category by stream and category precedence. For example, PP0 host-kv-copy is 10.822 ms in the reference and 56.951 ms in `exclusive_attribution`.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-trace_validate.py](content/items/artifacts/003-trace_validate.py)
- [004-step_breakdown.py](content/items/artifacts/004-step_breakdown.py)
- [005-split_steps.py](content/items/artifacts/005-split_steps.py)

### CPU span replay


Set `TMPDIR` to an existing writable task scratch directory. From this Handoff directory, run `sh content/replay/replay.sh`. Each sample has its original source selection, classified event intervals, configuration and independently calculated reference. The portable `profile_spans.py` utility replays the actual intervals. The script writes each regenerated `*-observations.json` file to a new directory under `TMPDIR`, compares it byte for byte with the retained file of the same name in `content/replay/`, and exits non-zero on any difference. The retained files are not modified.

## Limitations

The P capture is warmup and D is early decode. Unmatched correlations prevent a complete steady-state profile.

006-B0-decode-20261205.analysis.txt is the source's December 5 analysis of the four B0 decode traces, kept as that original output and not as per-step evidence. It divides each whole trace of 428–499 s by its 10 recorded steps, so its per-step figures, such as 28.25 ms of GPU time per step and 1.165 ms of alloc_extend_kernel per step on DP0, count per-request PD pre-allocation bursts as step time. Source RUNLOG D36 (RUNLOG.zh-CN.md line 52) retracted that attribution: the decode forward bursts contain no alloc_extend or DtoH work, and the pre-allocation bursts add up to about 55 ms of GPU time over the whole trace. D63 in 007 places these captures in the AIPerf warmup.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- 001-1796479663.114434-TP-0-PP-0.trace.json.gz (gzip parts) [01](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part001-of-006.gz) [02](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part002-of-006.gz) [03](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part003-of-006.gz) [04](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part004-of-006.gz) [05](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part005-of-006.gz) [06](content/items/artifacts/001-1796479663.114434-TP-0-PP-0.trace.json.part006-of-006.gz)
- 002-1796452249.3710055-TP-0-DP-0.trace.json.gz (gzip parts) [01](content/items/artifacts/002-1796452249.3710055-TP-0-DP-0.trace.json.part001-of-003.gz) [02](content/items/artifacts/002-1796452249.3710055-TP-0-DP-0.trace.json.part002-of-003.gz) [03](content/items/artifacts/002-1796452249.3710055-TP-0-DP-0.trace.json.part003-of-003.gz)
- [003-trace_validate.py](content/items/artifacts/003-trace_validate.py)
- [004-step_breakdown.py](content/items/artifacts/004-step_breakdown.py)
- [005-split_steps.py](content/items/artifacts/005-split_steps.py)
- [006-B0-decode-20261205.analysis.txt](content/items/artifacts/006-B0-decode-20261205.analysis.txt) (source per-step analysis that RUNLOG D36 retracted; see Limitations)
- [007-RUNLOG.md](content/items/artifacts/007-RUNLOG.md)
- [Actual trace interval replay](content/replay/replay.sh)
- [actual-early-decode-dp0-verify-step-observations](content/replay/actual-early-decode-dp0-verify-step-observations.json)
- [actual-warmup-prefill-pp0-gpu-burst-observations](content/replay/actual-warmup-prefill-pp0-gpu-burst-observations.json)
