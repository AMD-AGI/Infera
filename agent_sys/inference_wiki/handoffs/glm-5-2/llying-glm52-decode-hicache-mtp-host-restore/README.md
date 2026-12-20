# GLM-5.2 decode hicache mtp host restore

**Tags** `agent_sys_type:handoff` `arch:mtp` `attention:dsa` `bottleneck:cache` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 24 GLM-5.2 SGLang v0.5.19 era, P/D TP4/DP4, EAGLE topk=1, decode radix + L2 host tier. Constrained decode GPU KV 200,000 tokens/rank, host pool 60 GB / 1,318,592 tokens. The forced-eviction probe explicitly exercises real restore; ordinary GSM8K alone leaves L2 inactive.

Original run identities: `C HiCache+MTP native gate`, `C L2 restore 96 known-answer probes`.

## Results

With the validated decode radix compatibility path, HiCache restored target+draft KV and DSA indexer from the host pool under MTP. Startup showed 78 target +1 draft=79 packed KV layers. Native real-acceptance 1319-question GSM8K strict/flexible 0.9727. L2 probe: 8 writes +80 distractor +8 reuse requests correct; repeated documents had 162,304/162,607 prompt tokens (99.8%) restored from D host cache.

Comparison: Stock runtime rejects HiCache+disabled radix; after compatible radix enablement and guard removal, verify packed target/draft/indexer layer count and staged load-back. Reuse stage uses known answers after deliberate GPU eviction.

Validation: c-l2-probe.json pass=true and reuse_prompt_tokens=162607; source records exact host-load delta and 96/96 known answers, raw GSM8K JSON and before/after metrics retained. Measured correctness and actual host restore qualify the effect at cache enablement boundary.

### Retained output and validation examples

- [002-l2_probe.py](content/items/artifacts/002-l2_probe.py)
- [004-c-l2-probe.json](content/items/artifacts/004-c-l2-probe.json)
- [005-results_2026-09-24T10-43-38.939693.json](content/items/artifacts/005-results_2026-09-24T10-43-38.939693.json)
- [006-c-metrics-before-gsm8k.prom](content/items/artifacts/006-c-metrics-before-gsm8k.prom)
- [007-c-metrics-after-gsm8k.prom](content/items/artifacts/007-c-metrics-after-gsm8k.prom)
- [008-worker-health.json](content/items/artifacts/008-worker-health.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-repro_decode_hicache_args.py](content/items/artifacts/001-repro_decode_hicache_args.py)
- [002-l2_probe.py](content/items/artifacts/002-l2_probe.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"out": "${WIKI_PATH_001}",` | [004-c-l2-probe.json](content/items/artifacts/004-c-l2-probe.json) (line 6) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-repro_decode_hicache_args.py](content/items/artifacts/001-repro_decode_hicache_args.py)
- [002-l2_probe.py](content/items/artifacts/002-l2_probe.py)
- [003-repro-decode-hicache-args.txt](content/items/artifacts/003-repro-decode-hicache-args.txt)
- [004-c-l2-probe.json](content/items/artifacts/004-c-l2-probe.json)
- [005-results_2026-09-24T10-43-38.939693.json](content/items/artifacts/005-results_2026-09-24T10-43-38.939693.json)
- [006-c-metrics-before-gsm8k.prom](content/items/artifacts/006-c-metrics-before-gsm8k.prom)
- [007-c-metrics-after-gsm8k.prom](content/items/artifacts/007-c-metrics-after-gsm8k.prom)
- [008-worker-health.json](content/items/artifacts/008-worker-health.json)
