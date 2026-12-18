# Correctness under performance tuning

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/correctness/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

**What this is.** The parent node of the correctness branch of the PD-AgentX tuning tree. It is not a throughput lever. It applies to every PD deployment that is tuned under a correctness waiver, in particular with speculative decoding (MTP / EAGLE) benchmarked at a forced acceptance length, DP attention, CUDA/HIP graphs, chunked or pipeline-parallel prefill and fast collective paths. Transferability: **[agnostic]** (the method and the failure classes); the concrete bugs are ROCm / aiter / SGLang / DSA specific and are labelled so.

**What happened on GLM-5.2, in four facts.** 1. Every throughput number of the campaign was measured with simulated acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at EAGLE 3/1/4). Stability faults were found with a localization ladder, not by reading host stacks: the index_share decode MAF (child `index-share-maf`) was an eager IDLE (DP-padding) draft step reading stale indexer metadata (experiment + code read); a prefill hang was ranks in different all-reduce backends (second-hand, teammate rocgdb capture); a decode hang was a rank-local KV-release decision (code read + CPU tests; GPU repro not run).

**Takeaway for a new model.** Build the real-acceptance gate (child `correctness-gates`) before the first throughput run, re-run it on every lever that touches numerics, communication, the KV path, the speculative path or idle/padded ranks, and on the final stack; measure the price of each unsafe flag next to the fast config; and when something breaks, bisect one knob per round with the methods below (inline `garble-bisect-method`, `gpu-fault-localization`). Report the garble-free envelope separately from the simulated-acceptance peak.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/correctness/items/env/environment.md)

## Results

- **llr6 vs llr5 (decode custom AR on)** — 40937 (reference: 40,777 (off)).
- **cx90 correctness suite** — 22/23 (reference: same config at sim 3.61).
- **idxf1a/b/c (idle fix)** — 0 decode MAF in A1+A2 on 3 nodes (reference: 8 faulting rounds, faults 23-100 min into load).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/correctness/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/correctness/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/correctness/README.md)
