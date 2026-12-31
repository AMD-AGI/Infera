# DeepSeek-V4.1 Flash vLLM prefill critical path and exposed communication

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:routed-moe` `main-kernel:sparse-mla` `main_propose:analysis` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Separate exposed communication from summed kernel time in prefill.

## Run and environment

1P1D four MI355X, c30, profiler on, smoke synthetic serial requests, PROFILE_AT=1, 16,384/rank P; no formal score or D profile claim.

Original run identities: `cr-A-025-k92-pprof-diag-1202T1333`.

## Results

Successful P smoke profile, rc 0 and 4 traces, two original P summary files retained. Read-only critical-path report: three warm 16k-token steps/rank average 218.3ms. MoE GEMM 67ms, dense GEMM 41ms, exposed MoE AG/RS 19.7ms vs 60.8ms raw sum; shared expert exposure 8.9ms vs 13.4ms raw sum, union GPU idle 10.3ms; 20 full-token layers only. Useful source table distinguishes exposure from duration sum and estimates specific head/tail waits.

Comparison: Compare overlapping stream intervals within captured step, union exposure. Against production steady step log only for scope contrast; no causal optimization measurement.

Validation: Actual source summary documents smoke success, profile capture and rc 0 after 7 min; rank summary files authentic. The analysis is from real trace, not a synthetic profile. Raw full trace events were not committed.

### Retained output and validation examples

- [004-summary.txt](content/items/artifacts/004-summary.txt)

## Reproduction

Select the three warm 16k-token steps on each P rank. Compare interval union against the raw all-gather and reduce-scatter sum. Restrict the reported full-token breakdown to the 20 covered layers.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-d_step_breakdown.py](content/items/artifacts/002-d_step_breakdown.py)
- [003-p_step_breakdown.py](content/items/artifacts/003-p_step_breakdown.py)

## Limitations

The capture used serial smoke inputs. The retained summaries cannot independently reproduce interval overlap without the original events.

Full trace JSON events / actual critical-path parser output generation replay unavailable, source report table and original trace summaries retained; no claim of recomputing interval union from summaries.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-p-step-breakdown.md](content/items/artifacts/001-p-step-breakdown.md)
- [002-d_step_breakdown.py](content/items/artifacts/002-d_step_breakdown.py)
- [003-p_step_breakdown.py](content/items/artifacts/003-p_step_breakdown.py)
- [004-summary.txt](content/items/artifacts/004-summary.txt)
- [005-trace-p-dp0_pp0_tp0_dcp0_ep0_rank0.1796218770553710190.pt.trace.json.txt](content/items/artifacts/005-trace-p-dp0_pp0_tp0_dcp0_ep0_rank0.1796218770553710190.pt.trace.json.txt)
- [006-trace-p-dp1_pp0_tp0_dcp0_ep1_rank0.1796218770549701234.pt.trace.json.txt](content/items/artifacts/006-trace-p-dp1_pp0_tp0_dcp0_ep1_rank0.1796218770549701234.pt.trace.json.txt)
- [007-LOG.md](content/items/artifacts/007-LOG.md)
