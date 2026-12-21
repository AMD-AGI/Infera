# GLM-5.2 dcp4 runtime stability bundle

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:stability` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `metric:memory-headroom` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 SGLang v0.5.22 PP4 prefill + DCP4 decode, 4+4 MI355X, C80. Production experiment Plan A bundle versus earlier DCP attempts aborting ~6 min into score. Scope is stable DCP deployment enablement and measured memory headroom, not superiority to DPA4.

Original run identities: `dcp4-c80`, `dcp4-c80-mem090`, `dcp4a-hc-correct`, `dcp4a-c80 c80-1023T0508`.

## Results

Before at memory .92 and .90, DCP4 aborts with HSA out-of-resources after sudden KV occupancy .19→.96/.16→.98; postcapture headroom5.42/11.02GB. Plan A raises postcapture headroom17.45GB (10,864,128 KV tokens), keeps decode allocator stable274.4–274.9GiB, completes full C80 with 8,012 successful and 5 client invalid, no abort or guard trigger. Independent native quality and stage transport pass. Throughput30,903 vs DPA4 37,310 (−17.2%), so not a max-tput alternative absent a DCP requirement.

Comparison: Two earlier aborted DCP4 C80 arms, then four-change Plan A bundle: conditional cache reclaim, cross-node pack/queue repair, max running128 equal graph coverage, split indexer. No individual contribution isolated. DPA4 score supplied for cost boundary only.

Validation: Raw DCP4A GSM8K JSON strict .969674, flexible .971190, smoke6/6 including repeated long prefix, actual acceptance median4.53; raw startup text and full benchmark metrics retained. Gate exercised PP cached-prefix transfer path explicitly.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Individual A bundle effect not isolated; an ablation is a future experiment, not evidence of a missing source Handoff.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-kit-v8-dcp4a.diff](content/items/artifacts/001-kit-v8-dcp4a.diff)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [003-smoke.jsonl](content/items/artifacts/003-smoke.jsonl)
- [004-gsm8k-results.json](content/items/artifacts/004-gsm8k-results.json)
- [005-decode-startup-and-xfer.txt](content/items/artifacts/005-decode-startup-and-xfer.txt)
- [006-agentx_conc80.json](content/items/artifacts/006-agentx_conc80.json)
- [007-runtime.env](content/items/artifacts/007-runtime.env)
- [008-engine-config.env](content/items/artifacts/008-engine-config.env)
- [009-benchmark_command.txt](content/items/artifacts/009-benchmark_command.txt)
- [010-decode.prom](content/items/artifacts/010-decode.prom)
