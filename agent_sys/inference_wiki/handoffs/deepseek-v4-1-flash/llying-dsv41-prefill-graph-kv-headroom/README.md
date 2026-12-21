# DeepSeek-V4.1 Flash prefill graph KV headroom

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:cache` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

DeepSeek-V4.1 Flash vLLM MI355X, P/D DP2+TP1, naive DP AG/RS, P 16k eager steps, D graph mode remains FULL_DECODE_ONLY. The early c1/c2 allocation probe belongs to the invalid P-FP4 dequant epoch; allocation is measured at startup before that arithmetic executes. Corrected c15/k39 adoption and independent accuracy demonstrate validity of the graph setting.

Original run identities: `a02-c1-c768`, `a03-c2-c768`, `d03-c15-p4pass-c832-n04`, `f05-k39-c1152`.

## Results

Single graph-mode change: P available KV 75.94 -> 88.36 GiB (+12.42 GiB, +16.36%); rank0 KV capacity 37,269,384 -> 43,365,164 tokens (+16.35%). Old P graph capture allocated 12.20 and 11.52 GiB on rank0. Corrected c15 retained graph NONE and allocated 88.84 GiB / 43,600,963 KV tokens per rank; corrected k39/f05 retained NONE at a different 32k-step shape with 90.62 GiB. Capacity result only, no old serving score credited.

Comparison: a02 c1 with P PIECEWISE graph vs a03 c2 with --compilation-config {"cudagraph_mode":"NONE"} as the sole arm change. Exact P startup KV allocations in the raw logs. c15 and f05 are subsequent correctness-qualified deployments, not performance controls for the old pair.

Validation: Source LOG:128 explicitly invalidates b3..d02 P numerics; no old E2E improvement is admitted. Actual d03 retained gate GSM8K 196/200 and needles 32/32 at 16k,64k,128k. f05 GSM8K 194/200, all those needles 32/32. Both actual command lines specify P NONE and independent D FULL_DECODE_ONLY.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- A numerically correct single-variable old c1/c2 end-to-end comparison is absent; do not reconstruct it as a serving example.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-c15-pfp4pass.sh](content/items/artifacts/002-c15-pfp4pass.sh)
- [003-c2-pnograph.sh](content/items/artifacts/003-c2-pnograph.sh)
- [006-prefill.log.excerpt.txt](content/items/artifacts/006-prefill.log.excerpt.txt)
- [009-prefill.log.excerpt.txt](content/items/artifacts/009-prefill.log.excerpt.txt)
- [010-gsm8k.jsonl](content/items/artifacts/010-gsm8k.jsonl)
- [011-needle128k.jsonl](content/items/artifacts/011-needle128k.jsonl)
- [012-needle16k.jsonl](content/items/artifacts/012-needle16k.jsonl)
- [013-needle64k.jsonl](content/items/artifacts/013-needle64k.jsonl)
- [014-arm.sh](content/items/artifacts/014-arm.sh)
- [015-decode.cmd](content/items/artifacts/015-decode.cmd)
- [016-prefill.cmd](content/items/artifacts/016-prefill.cmd)
- [017-prefill.log.excerpt.txt](content/items/artifacts/017-prefill.log.excerpt.txt)
- [018-gsm8k.jsonl](content/items/artifacts/018-gsm8k.jsonl)
- [019-decode.cmd](content/items/artifacts/019-decode.cmd)
- [020-prefill.cmd](content/items/artifacts/020-prefill.cmd)
- [021-prefill.log.excerpt.txt](content/items/artifacts/021-prefill.log.excerpt.txt)
