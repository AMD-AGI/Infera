# DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline

**Tags** `agent_sys_type:handoff` `main_propose:e2e` `scope:di` `kind:handoff` `stage:d` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed`

## Purpose

Anchor the medium-concurrency decode workflow on the unprofiled C320
timing baseline and preserve its load and repeat boundary.

## Schema

[Measured summary](items/text.json) contains the allowlisted headline,
D running statistics and estimated D step medians, request-length
statistics, same-configuration repeat measures, image digest and pinned
source record. Timing used simulated acceptance 3.51.

## Result

The 2P1D run on eight MI355X GPUs reported 187,917.9 total tokens/s/GPU,
9.80 ms TPOT p50, 10.61 ms p90 and 1.076 s TTFT p50. The profiling-phase
window contained 4,010 D log lines, with running p50 29 and p90 36 per
attention-DP rank. The estimate of D step p50 at B 21–40 was 34.55 ms in
the client-log 1,200 s window.

The same-configuration repeat on a different node recorded 9.85 ms
TPOT p50 and 187,697.8 total tokens/s/GPU. These two measurements quantify
the observed cross-node change. Measure a local native repeat band
before using a same-node candidate A/B to decide promotion.

## Boundary

The extract supports planning and inspection. Recollect the authorized
client timeline, rank-local D decode log, resolved launch and repeat
artifacts to run the live baseline leaf on a new deployment. See the
[workflow](../../../../workflows/decode-kernel-optimization/README.md).
