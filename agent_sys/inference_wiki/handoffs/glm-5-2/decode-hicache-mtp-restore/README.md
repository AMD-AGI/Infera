# Decode host-tier restoration with native MTP and DSA

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Decode host-tier restoration with native MTP and DSA.

## Run and environment

Same GLM-5.2 radix-enabled historical deployment. Native gate with deliberately constrained decode device KV 200,000 tokens/rank and host KV 60 GB (1,318,592 tokens). Host pool handles target layers 78, one draft layer and DSA indexer, 79 total layers. HiCache write-through, kernel io, page_first.

### Additional run details

`C HiCache+MTP native gate`, `C L2 restore 96 known-answer probes`.

## Results

Stock configuration rejected decode host cache with MTP; patched startup succeeds. Native full fixed-shot GSM8K 0.9727. Seed/flood/reuse probe: 8/8, 80/80 and 8/8 correct, 162,304 of 162,607 prompt tokens (99.8%) restored from the decode host pool. Original c-l2-probe pass=true with all five checks true (correct answers, no request errors, host writes, eviction, loadback).

[Structured evidence](content/items/result/summary.json).

### Additional checks

The 96 known-answer requests comprised eight writes, eighty distractors and eight reuses. The independent device-eviction probe is needed to demonstrate host restoration.

## Reproduction

Use the retained radix+MTP compatibility patches and enable decode HiCache with the recorded kernel/page_first method; adjust the device pool to deliberately force eviction. Run the original l2_probe.py under native output: seed eight long documents, flood eighty other documents, ask independent questions about all eight seeded documents, and verify actual host backup, eviction and load-back counters plus answers. Run full native GSM8K.

### Additional replay inputs

Use the restricted probe capacities only for this test. Write eight documents, insert 80 distractors and revisit the eight documents. Verify answer checks and the host-load counter delta.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"out": "${WIKI_PATH_001}",` | [004-c-l2-probe.json](content/items/artifacts/004-c-l2-probe.json) (line 6) |

## Limitations

Verified host restoration functionality, not a positive C40 serving speedup. The full historical C40 HiCache arm lost 4.5% versus radix alone and increased decode step time. Admit the proven capability and its applicability boundary; evaluate target capacity pressure independently.

### Additional scope limits

An ordinary accuracy run may never evict the prefix. The probe budgets deliberately force restoration.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/restore-probe-report.txt)
- [Source artifact 2](content/items/result/source/c-l2-probe.json)
- [Source artifact 3](content/items/result/source/gsm8k-native.json)
- [Source artifact 4](content/items/code/l2_probe.py.txt)
- [Source artifact 5](content/items/code/01-sglang-decode-radix-allow-eagle.patch)

### Additional measurements and inputs

- [Recorded result and validation scope](content/result.json)
- [001-repro_decode_hicache_args.py](content/items/artifacts/001-repro_decode_hicache_args.py)
- [002-l2_probe.py](content/items/artifacts/002-l2_probe.py)
- [003-repro-decode-hicache-args.txt](content/items/artifacts/003-repro-decode-hicache-args.txt)
- [004-c-l2-probe.json](content/items/artifacts/004-c-l2-probe.json)
- [005-results_2026-09-24T10-43-38.939693.json](content/items/artifacts/005-results_2026-09-24T10-43-38.939693.json)
- [006-c-metrics-before-gsm8k.prom](content/items/artifacts/006-c-metrics-before-gsm8k.prom)
- [007-c-metrics-after-gsm8k.prom](content/items/artifacts/007-c-metrics-after-gsm8k.prom)
- [008-worker-health.json](content/items/artifacts/008-worker-health.json)
