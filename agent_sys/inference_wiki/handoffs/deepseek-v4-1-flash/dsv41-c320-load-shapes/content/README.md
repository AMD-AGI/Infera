# DeepSeek-V4.1-Flash C320 load and workset shapes

**Tags** `agent_sys_type:handoff` `main_propose:analysis` `scope:di` `kind:handoff` `stage:d` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed`

## Purpose

Supply rank-local running bins, input and output length limits and
graph padding information to the capture and workset decisions.

## Schema

[Measured load record](items/text.json) retains the two target bins,
the observed graph grid, six VERIFY and five draft tokens per request,
attention DP4, length caps, steady window and client context statistics.
The source fields pin the original analysis and workset-parameter
outputs in the reviewed knowledge revision.

## Result

The 5–20 minute steady window has 2,594 D decode lines. The per-rank
running shares are 0.2% for B 1–20, 95.3% for B 21–40 and 4.5% for
B >40. The window runs at p50 B32 and p90 B38. These are log-line
shares. Treat rank-max occupancy as a separate estimate of padding for
operations that execute globally.

The analysis reports ISL P90 300,117 and OSL P90 2,198 tokens. The
baseline summary's slightly different ISL P90 uses its own client
window. During decode, the request-time-weighted context P90 was
409,827 tokens, and 16.8% of decode time was above the ISL cap.
Separate request caps from context-dependent kernel rows.

For the measured graph policy, multiply the bucket by six to select
per-rank VERIFY rows. Verify the additional attention-DP max-padding
factor on the pinned implementation for global MoE or collective rows.
Retain coverage for the original route above the checked limits.

## Boundary

This is a projection of measured outputs. For a new deployment,
recompute from the baseline's request records, rank-local decode lines
and captured graph buckets. See the [workflow](../../../../workflows/decode-kernel-optimization/README.md).
