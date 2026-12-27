# DeepSeek-V4.1-Flash C320 load and workset shapes

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:csa2` `attention:swa` `engine:sglang` `hardware:mi355x` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d` `goal:reduce-tpot`

**Primary evidence** [Archived record](content/README.md)

**Producing task** [decode-kernel-optimization](../../../workflows/decode-kernel-optimization/README.md)

## Purpose

Supply rank-local running bins, input and output length limits and graph padding information to the capture and workset decisions.

## Run and environment

The SGLang C320 2P1D baseline used attention DP4. The 5–20 minute window contains 2,594 rank-local decode log lines. VERIFY contributes six rows per request and draft contributes five.

## Results

The p50/p90 running counts were 32/38. B21–40 accounted for 95.3% of log lines. Request ISL and OSL p90 were 300,117 and 2,198 tokens. Decode-time-weighted context p90 was 409,827 tokens.

## Reproduction

Use the [load extract](content/items/text.json) to identify bins and graph buckets. Align request records and rank logs to the steady window, recount occupancy and multiply each VERIFY bucket by six.

## Limitations

Rank-local log shares do not establish the global padded shape. Check the attention-DP maximum and keep a fallback for longer contexts.

## Evidence

- [Primary evidence record](content/README.md)
