# DeepSeek-V4.1 Flash vLLM prefill shared-expert overlap on an auxiliary stream

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:communication` `bottleneck:scheduling` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:moe` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify that a separate shared-expert queue exposes less prefill communication.

## Run and environment

Early cluster A MI355X ROCm runtime with different hardware queues for high- and normal-priority HIP streams, P DP2 16k real-shaped steps, before the FP4 dequant bug introduced in b3. Active graph/runtime and token threshold must allow overlap.

Original run identities: `ag-overlap`, `priority-off`, `priority-on`, `R19`, `c30 gate`.

## Results

Real-shape 2-GPU microbench: serialized all-gather plus shared FP8 GEMMs 3.725 ms -> 3.075 ms when overlapped, 17.5% layer span saved (AG alone 3.071, GEMMs alone 0.621). Engine novel-input profile without priority: 856 large FP8 GEMMs all main queue, 0% overlap. With working high-priority auxiliary queue: 320 GEMMs (89 ms) moved; 74% of their time overlapped RCCL. All eight fresh requests complete; source R19 b2 P full step −3.5%, actual trace 77% overlap. Scope measured overlap, not independently proven +2.1% end-to-end.

Comparison: The all-gather microbenchmark isolates serialized vs overlapped real-shaped AG+GEMMs; actual engine observations compare aux-priority off/on and observe hardware-queue placement. R19 author-reported A/B on same node, but GATE=0 and A first run, so no causal E2E score claim.

Validation: Pre-b3 overlap changes scheduling rather than arithmetic. Actual smoke on the corrected active path completed eight fresh long requests. Later corrected c30 gate documents both aux_prio and relevant expert path active; retained c30 raw gate GSM8K 196/200, all needles 32/32, kv-aware 8/8. No separate strict R19 correctness export survives.

## Reproduction

Time serialized and overlapped all-gather plus GEMM at the same shape. In the novel-input engine probe, compare actual queue placement and overlap with auxiliary priority off and on.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-r15-shexp.sh](content/items/artifacts/001-r15-shexp.sh) (line 5) |

## Limitations

The eight requests are smoke evidence. A priority request alone cannot establish that RCCL and GEMMs occupy separate hardware queues.

R19 paired E2E score export and strict gate log are absent. Do not reconstruct R19 as a complete serving Handoff.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-r15-shexp.sh](content/items/artifacts/001-r15-shexp.sh)
- [002-aux_prio.py](content/items/artifacts/002-aux_prio.py)
- [003-aux-prio-overlap.txt](content/items/artifacts/003-aux-prio-overlap.txt)
- [004-engine-probe-engine-probe.txt](content/items/artifacts/004-engine-probe-engine-probe.txt)
- [005-job-ag-overlap.txt](content/items/artifacts/005-job-ag-overlap.txt)
- [006-rccl_overlap_test.py](content/items/artifacts/006-rccl_overlap_test.py)
- [007-shexp_overlap.py](content/items/artifacts/007-shexp_overlap.py)
- [008-cr-001-c30-gate-summary.txt](content/items/artifacts/008-cr-001-c30-gate-summary.txt)
