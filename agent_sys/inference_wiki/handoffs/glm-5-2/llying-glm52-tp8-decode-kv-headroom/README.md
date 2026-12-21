# GLM-5.2 tp8 decode KV headroom

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `metric:interactivity` `metric:kv-capacity` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 MXFP4, MI355X, SGLang v0.5.22 family, PP4 prefill, TP/DP-attention decode, true PTPC draft MoE restored by #45800; compared 4+4 C104 and 2xPP4 + TP8 C208 at the same offered lanes/GPU. AgentX SIM 2.99 in throughput windows, independent native acceptance gate.

Original run identities: `arm-C-prod-ptpcfix C104`, `arm-C-2p1d-ptpcfix C208`.

## Results

TP8 KV capacity 4,069,696 vs TP4 3,093,376 tokens/rank (+31.6%); decode preallocation wait occupancy 2.6 to 0.2 requests, p50/p90 interactivity 70.8/61.9 to 77.2/65.7 (+9%/+6%); throughput 53,666 to 54,094 tok/s/GPU (+0.8%, within noise). Decode shifted from KV-capacity pressure toward waiting for prefill; P queues increased. At matched busiest-rank running requests TP8 recorded ~3 ms shorter decode steps.

Comparison: Same repaired #45800 production bundle at two shapes; 8 vs 16 total GPUs and C104 vs C208. This validates a scoped capacity/admission and interactivity outcome, not an isolated independent effect of TP degree or a universal throughput gain.

Validation: TP8 native gate 6/6 smoke, 196/200 correct, no malformed/garbled, one token-cap hit, 32/32 needle and 31/32 long-prefix, true AL3.43. TP4 native gate 198/200 and AL3.60; full production gate 1,319 questions .971, native AL3.62. Exact compressed TP8 and TP4 probe artifacts retained.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Original long-window request-level dataset is not tracked; the preserved measured score/queue output and exact native gate cover the stated aggregate experience.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-arm-C-2p1d-ptpcfix.env](content/items/artifacts/001-arm-C-2p1d-ptpcfix.env)
- [002-arm-C-prod-ptpcfix.env](content/items/artifacts/002-arm-C-prod-ptpcfix.env)
- [003-32i-opt-2p1dfix-gate.sh](content/items/artifacts/003-32i-opt-2p1dfix-gate.sh)
- [004-33-opt-2p1d-score.sh](content/items/artifacts/004-33-opt-2p1d-score.sh)
- [005-score-2p1d.txt](content/items/artifacts/005-score-2p1d.txt)
- [006-score-Cptpcfix.txt](content/items/artifacts/006-score-Cptpcfix.txt)
- [007-arm-C-2p1d-ptpcfix-1104T0513.probe.jsonl.gz](content/items/artifacts/007-arm-C-2p1d-ptpcfix-1104T0513.probe.jsonl.gz)
- [008-arm-C-2p1d-ptpcfix-1104T0513.longctx-1-16000.jsonl.gz](content/items/artifacts/008-arm-C-2p1d-ptpcfix-1104T0513.longctx-1-16000.jsonl.gz)
- [009-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz)
