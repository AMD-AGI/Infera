# DeepSeek-V4.1 Flash prefill critical path k92

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:routed-moe` `main-kernel:sparse-mla` `main_propose:analysis` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

1P1D four MI355X, c30, profiler on, smoke synthetic serial requests, PROFILE_AT=1, 16,384/rank P; no formal score or D profile claim.

Original run identities: `cr-A-025-k92-pprof-diag-1202T1333`.

## Results

Successful P smoke profile, rc0 and4 traces, two original P summary files retained. Read-only critical-path report: three warm16k-token steps/rank average218.3ms. MoE GEMM67ms, dense GEMM41ms, exposed MoE AG/RS19.7ms vs60.8ms raw sum; shared expert exposure8.9ms vs13.4ms raw sum, union GPU idle10.3ms; 20 full-token layers only. Useful source table distinguishes exposure from duration sum and estimates specific head/tail waits.

Comparison: Compare overlapping stream intervals within captured step, union exposure. Against production steady step log only for scope contrast; no causal optimization measurement.

Validation: Actual source summary documents smoke success, profile capture and rc0 after7 min; rank summary files authentic. The analysis is from real trace, not a synthetic profile. Raw full trace events were not committed.

### Retained output and validation examples

- [004-summary.txt](content/items/artifacts/004-summary.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-d_step_breakdown.py](content/items/artifacts/002-d_step_breakdown.py)
- [003-p_step_breakdown.py](content/items/artifacts/003-p_step_breakdown.py)

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full trace JSON events / actual critical-path parser output generation replay unavailable, source report table and original trace summaries retained; no claim of recomputing interval union from summaries.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-p-step-breakdown.zh-CN.md](content/items/artifacts/001-p-step-breakdown.zh-CN.md)
- [002-d_step_breakdown.py](content/items/artifacts/002-d_step_breakdown.py)
- [003-p_step_breakdown.py](content/items/artifacts/003-p_step_breakdown.py)
- [004-summary.txt](content/items/artifacts/004-summary.txt)
- [005-trace-p-dp0_pp0_tp0_dcp0_ep0_rank0.1796218770553710190.pt.trace.json.txt](content/items/artifacts/005-trace-p-dp0_pp0_tp0_dcp0_ep0_rank0.1796218770553710190.pt.trace.json.txt)
- [006-trace-p-dp1_pp0_tp0_dcp0_ep1_rank0.1796218770549701234.pt.trace.json.txt](content/items/artifacts/006-trace-p-dp1_pp0_tp0_dcp0_ep1_rank0.1796218770549701234.pt.trace.json.txt)
- [007-LOG.zh-CN.md](content/items/artifacts/007-LOG.zh-CN.md)
