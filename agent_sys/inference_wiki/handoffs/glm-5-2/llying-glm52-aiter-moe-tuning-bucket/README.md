# GLM-5.2 aiter moe tuning bucket

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:aiter-fused-moe` `main_propose:inprocess` `method:gemm-tuning` `metric:operator-latency` `model:glm-5-2` `moe:routed` `precision:mxfp4` `quality:operator-validated` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/gemm_retune/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 MXFP4 decode TP8, hidden6144, expert intermediate256, 257 experts and top9, graph replay four independent random weight sets. Live 2P1D C208 graph bs20–24 yields M640–768. Scope is verified operator choice and matched graph-kernel timing.

Original run identities: `moe_i256_keys`, `TP8 C208 baseline trace`, `PP8 combined tuned-kernel trace`.

## Results

Actual original graph replay event median auto→k512 at M704 is 191.826→168.666us (−12.1%, SQNR48.7dB); M576–832 lower table rows save 6–14%. A modified 1024 row dispatches at M704/768 at 170.6/179.2us vs191.8/195.8us. Production per-layer MoE in graph improved ~8us (~0.6ms per step).

Comparison: One operator, same shape, random input, identical weight sets and kernel timing protocol, change lookup row only. Production graph comparison comes from a bundle of three tuning changes and differs in placement/load context, so do not assign a global throughput effect; isolate per-call MoE timing.

Validation: Raw moe_i256_keys.json records unchanged shape and SQNR against first arm at each M, including 48.7dB at M704. Source describes 48–49dB differences from tile/atomic order and direct table-selection validation. The earlier unrelated KF inter512 random-input launcher mismatch was scoped out, and this arm uses TP8 intermediate256.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Raw live graph capture not tracked in this tree; derived per-call trace tables and stand-alone operator probe are retained. The complete claimed operator experiment can be reconstructed from original source.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-moe_bench.py](content/items/artifacts/001-moe_bench.py)
- [002-moe_i256_keys.json](content/items/artifacts/002-moe_i256_keys.json)
- [003-glm5_fp4_tuned_fmoe.csv](content/items/artifacts/003-glm5_fp4_tuned_fmoe.csv)
- [004-tune_top.txt](content/items/artifacts/004-tune_top.txt)
- [005-kbybs_tp8_baseline.txt](content/items/artifacts/005-kbybs_tp8_baseline.txt)
- [006-kbybs_tp8_kopt_pp8.txt](content/items/artifacts/006-kbybs_tp8_kopt_pp8.txt)
