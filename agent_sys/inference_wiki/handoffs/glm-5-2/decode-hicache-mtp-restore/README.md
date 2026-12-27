# Decode host-tier restoration with native MTP and DSA

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Decode host-tier restoration with native MTP and DSA.

## Run and environment

Same GLM-5.2 radix-enabled historical deployment. Native gate with deliberately constrained decode device KV 200,000 tokens/rank and host KV 60 GB (1,318,592 tokens). Host pool handles target layers 78, one draft layer and DSA indexer, 79 total layers. HiCache write-through, kernel io, page_first.

## Results

Stock configuration rejected decode host cache with MTP; patched startup succeeds. Native full fixed-shot GSM8K 0.9727. Seed/flood/reuse probe: 8/8, 80/80 and 8/8 correct, 162,304 of 162,607 prompt tokens (99.8%) restored from the decode host pool. Original c-l2-probe pass=true with all five checks true (correct answers, no request errors, host writes, eviction, loadback).

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the retained radix+MTP compatibility patches and enable decode HiCache with the recorded kernel/page_first method; adjust the device pool to deliberately force eviction. Run the original l2_probe.py under native output: seed eight long documents, flood eighty other documents, ask independent questions about all eight seeded documents, and verify actual host backup, eviction and load-back counters plus answers. Run full native GSM8K.

## Limitations

Verified host restoration functionality, not a positive C40 serving speedup. The full historical C40 HiCache arm lost 4.5% versus radix alone and increased decode step time. Admit the proven capability and its applicability boundary; evaluate target capacity pressure independently.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/restore-probe-report.txt)
- [Source artifact 2](content/items/result/source/c-l2-probe.json)
- [Source artifact 3](content/items/result/source/gsm8k-native.json)
- [Source artifact 4](content/items/code/l2_probe.py.txt)
- [Source artifact 5](content/items/code/01-sglang-decode-radix-allow-eagle.patch)
