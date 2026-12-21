# DeepSeek-V4.1 Flash prefill shared expert aux

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:communication` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:moe` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

Early Crusoe MI355X ROCm runtime with different hardware queues for high- and normal-priority HIP streams, P DP2 16k real-shaped steps, before the FP4 dequant bug introduced in b3. Active graph/runtime and token threshold must allow overlap.

Original run identities: `313052`, `313262`, `313263`, `R19/job313726`, `c30 gate`.

## Results

Real-shape 2-GPU microbench: serialized all-gather plus shared FP8 GEMMs 3.725 ms -> 3.075 ms when overlapped, 17.5% layer span saved (AG alone3.071, GEMMs alone0.621). Engine novel-input profile without priority: 856 large FP8 GEMMs all main queue, 0% overlap. With working high-priority auxiliary queue: 320 GEMMs (89 ms) moved; 74% of their time overlapped RCCL. All eight fresh requests complete; source R19 b2 P full step −3.5%, actual trace77% overlap. Scope measured overlap, not independently proven +2.1% end-to-end.

Comparison: job313052 isolates serialized vs overlapped real-shaped AG+GEMMs; actual engine jobs313262/313263 compare aux-priority off/on and observe hardware-queue placement. R19 author-reported A/B on same node, but GATE=0 and A first run, so no causal E2E score claim.

Validation: Pre-b3 overlap changes scheduling rather than arithmetic. Actual smoke on the corrected active path completed eight fresh long requests. Later corrected c30 gate documents both aux_prio and relevant expert path active; retained c30 raw gate GSM8K196/200, all needles 32/32, kv-aware8/8. No separate strict R19 correctness export survives.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- R19 paired E2E score export and strict gate log are absent. Do not reconstruct R19 as a complete serving Handoff.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-r15-shexp.sh](content/items/artifacts/001-r15-shexp.sh)
- [002-aux_prio.py](content/items/artifacts/002-aux_prio.py)
- [003-aux-prio-overlap.txt](content/items/artifacts/003-aux-prio-overlap.txt)
- [004-engine-probe-313053.txt](content/items/artifacts/004-engine-probe-313053.txt)
- [005-job-313052.txt](content/items/artifacts/005-job-313052.txt)
- [006-rccl_overlap_test.py](content/items/artifacts/006-rccl_overlap_test.py)
- [007-shexp_overlap.py](content/items/artifacts/007-shexp_overlap.py)
- [008-cr-001-c30-gate-summary.txt](content/items/artifacts/008-cr-001-c30-gate-summary.txt)
