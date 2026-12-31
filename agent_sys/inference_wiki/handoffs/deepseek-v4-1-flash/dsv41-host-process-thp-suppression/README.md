# DeepSeek-V4.1 Flash vLLM process-local THP suppression with the VMM pool

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:host-memory` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Check for host compaction pressure while repeatedly exercising the VMM pool.

## Run and environment

MI355X vLLM 1P1D r4-hipvmm, pre-b3 correct arithmetic, process-local prctl THP control in engine Python processes, VMM pool already enabled. Early scope a 20-cycle hang/traffic repro, not a formal score. Co-tenanted node and system host fault counters.

Original run identities: `hangE`, `hangF`.

## Results

Observed service repro bundle: hangE to hangF at same co-tenant, KFD service evictions 54/46s ->0, compact_stall 221->0 and thp_fault_alloc 2413->0; UMBP read/write 0 failures. hangF raw 20 cycles, elapsed 4976s, zero hangs and resets, every retained load result zero failed. Engine process THP_OFF suppresses own THP faults. The simultaneous requested VMM NUMA interleave is later shown non-effective on observed runtime, so credit no interleave mechanism or isolated all-eviction effect.

Comparison: hangE VMM pool vs hangF VMM pool + process THP_OFF + requested NUMA alternating allocation + a faster load cadence (IDLE_S 150→60 s, LOAD_S 300→150 s, BUDGET_S 9000→5400 s). Actual host counters fall as predicted by local THP suppression. Later source directly corrects VMM NUMA semantics. Exact isolated KFD effect is not established.

Validation: Raw hangF repro shows 20 successful cycles and no transfer failures, before FP4 numerical bug epoch. Local knob changes allocation policy rather than math. Corrected production foundation later retained it; source confirms residual co-tenant compaction still possible. Scope stability and compaction only.

## Reproduction

Compare hangE and hangF with the same co-tenant. Verify process-local THP suppression, read compaction and THP fault deltas, then inspect all 20 hangF cycles for resets or transfer failures.

The retained hang5 pipeline (011-pipeline_hang5.sh) preloads the UMBP pool shim built from umbp_vmm_pool.c (UMBP_POOL=vmm, the default) and mounts the step recorder (VPD_STEPLOG_*). 012-umbp_vmm_pool.c is the version whose log line hangF shows; 013-vpd_steplog.pth and 014-vpd_steplog.py were committed before both runs and are unchanged since.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-thp_off.pth](content/items/artifacts/001-thp_off.pth)
- [002-thp_off.py](content/items/artifacts/002-thp_off.py)
- [011-pipeline_hang5.sh](content/items/artifacts/011-pipeline_hang5.sh)
- [012-umbp_vmm_pool.c](content/items/artifacts/012-umbp_vmm_pool.c)
- [013-vpd_steplog.pth](content/items/artifacts/013-vpd_steplog.pth)
- [014-vpd_steplog.py](content/items/artifacts/014-vpd_steplog.py)

## Limitations

The requested NUMA interleave was ineffective. Shared host counters can still include compaction initiated by other jobs. hangF also changed the load cadence and budget (004 and 009 line 1): it ran about twice as many load and idle cycles per hour, did not fill the UMBP pool and read 3–5.6 GiB from UMBP per cycle, less than hangE, so per-cycle compaction and fault exposure differ between the arms.

No isolated THP-only A/B of total KFD stall duration; the source reports a bundle and local THP fault counters.

hangE's UMBP pool shim: hangE started at 2026-11-25T11:10:46Z with the shim its test job had built after the padding change (EXPERIMENT.zh-CN.md:455). Its log line (210 chunks on NUMA node 0, 241664 bytes padded) has the format of the version committed 15 s later, a3587c47cbd43686447037b3e83b560c0f9e2e70:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/umbp_vmm_pool.c:1b82b0670150b89a226d47095ab104cfb9755c0ddee744431d01ec5c49f88aea. The retained 012-umbp_vmm_pool.c is the pinned revision's version, committed at 11:24:28Z; it adds the NUMA interleave that hangF's log shows (interleaved over 2 NUMA nodes, EXPERIMENT.zh-CN.md:506).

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
- [012-umbp_vmm_pool.c](content/items/artifacts/012-umbp_vmm_pool.c)
- [013-vpd_steplog.pth](content/items/artifacts/013-vpd_steplog.pth)
- [014-vpd_steplog.py](content/items/artifacts/014-vpd_steplog.py)
