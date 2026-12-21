# DeepSeek-V4.1 Flash host process thp suppression

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:host-memory` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

MI355X vLLM 1P1D r4-hipvmm, pre-b3 correct arithmetic, process-local prctl THP control in engine Python processes, VMM pool already enabled. Early scope a 20-cycle hang/traffic repro, not a formal score. Co-tenanted node and system host fault counters.

Original run identities: `hangE/job311359`, `hangF/job311611`.

## Results

Observed service repro bundle: hangE to hangF at same co-tenant, KFD service evictions54/46s ->0, compact_stall221->0 and thp_fault_alloc2413->0; UMBP read/write 0 failures. hangF raw 20 cycles, elapsed4976s, zero hangs and resets, every retained load result zero failed. Engine process THP_OFF suppresses own THP faults. The simultaneous requested VMM NUMA interleave is later shown non-effective on observed runtime, so credit no interleave mechanism or isolated all-eviction effect.

Comparison: hangE VMM pool vs hangF VMM pool + process THP_OFF + requested NUMA alternating allocation. Actual host counters fall as predicted by local THP suppression. Later source directly corrects VMM NUMA semantics. Exact isolated KFD effect is not established.

Validation: Raw hangF repro shows 20 successful cycles and no transfer failures, before FP4 numerical bug epoch. Local knob changes allocation policy rather than math. Corrected production foundation later retained it; source confirms residual co-tenant compaction still possible. Scope stability and compaction only.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- No isolated THP-only A/B of total KFD stall duration; the source reports a bundle and local THP fault counters.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-thp_off.pth](content/items/artifacts/001-thp_off.pth)
- [002-thp_off.py](content/items/artifacts/002-thp_off.py)
- [004-summary.txt](content/items/artifacts/004-summary.txt)
- [006-host-telemetry.txt.gz](content/items/artifacts/006-host-telemetry.txt.gz)
- [007-kfd-evictions.txt](content/items/artifacts/007-kfd-evictions.txt)
- [008-repro-1.txt](content/items/artifacts/008-repro-1.txt)
- [009-summary.txt](content/items/artifacts/009-summary.txt)
- [010-umbp.txt](content/items/artifacts/010-umbp.txt)
- [011-pipeline_hang5.sh](content/items/artifacts/011-pipeline_hang5.sh)
