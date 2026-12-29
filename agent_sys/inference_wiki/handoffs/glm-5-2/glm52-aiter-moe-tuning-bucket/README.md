# GLM-5.2 SGLang AITER fused MoE tuning rows for TP8 decode token buckets

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:aiter-fused-moe` `main_propose:inprocess` `method:gemm-tuning` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/gemm_retune/README.md).

## Purpose

Retune the MoE graph dispatch for the observed TP8 token buckets.

## Run and environment

GLM-5.2 MXFP4 decode TP8, hidden 6144, expert intermediate 256, 257 experts and top9, graph replay four independent random weight sets. Live 2P1D C208 graph bs 20–24 yields M640–768. Scope is verified operator choice and matched graph-kernel timing.

Original run identities: `moe_i256_keys`, `TP8 C208 baseline trace`, `PP8 combined tuned-kernel trace`, `PP8 bundle scores 62, 64c and 69a6n`.

## Results

Actual original graph replay event median auto→k512 at M704 is 191.826→168.666us (−12.1%, SQNR 48.7dB); M576–832 lower table rows save 6–14%. A modified 1024 row dispatches at M704/768 at 170.6/179.2us vs 191.8/195.8us. Production per-layer MoE in graph improved ~8us (~0.6ms per step).

Comparison: One operator, same shape, random input, identical weight sets and kernel timing protocol, change lookup row only. Production graph comparison comes from a bundle of three tuning changes and differs in placement/load context, so do not assign a global throughput effect; isolate per-call MoE timing. Serving was measured only in PP8 bundles, where prefill limits throughput: the MoE row plus the absorb configs scored 56,595 vs 56,593 tok/s/GPU for production on different node pairs (flat; interactivity p50/p90 +6.5%/+10%), and adding the KV cap scored 53,341 vs 54,506 without it on the same node pair on different days (about −2%).

Validation: Raw moe_i256_keys.json records unchanged shape and SQNR against first arm at each M, including 48.7dB at M704. Source describes 48–49dB differences from tile/atomic order and direct table-selection validation. The earlier unrelated KF inter 512 random-input launcher mismatch was scoped out, and this arm uses TP8 intermediate 256.

## Reproduction

Replay the M576–832 rows on four weight sets. Compare median events and SQNR at M704, then inspect the in-graph dispatch selected for batch sizes 20–24.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

## Limitations

The standalone replay and production graph include different work. A nearby table key need not select the same kernel. No serving throughput gain is attributable to the row change: its only end-to-end scores were PP8 bundles that were flat (with the absorb configs, 56,595 vs 56,593 tok/s/GPU across node pairs) or about 2% lower (with the KV cap, 53,341 vs 54,506 on the same node pair).

Raw live graph capture not tracked in this tree; derived per-call trace tables and stand-alone operator probe are retained. The complete claimed operator experiment can be reconstructed from original source.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-moe_bench.py](content/items/artifacts/001-moe_bench.py)
- [002-moe_i256_keys.json](content/items/artifacts/002-moe_i256_keys.json)
- [003-glm5_fp4_tuned_fmoe.csv](content/items/artifacts/003-glm5_fp4_tuned_fmoe.csv)
- [004-tune_top.txt](content/items/artifacts/004-tune_top.txt)
- [005-kbybs_tp8_baseline.txt](content/items/artifacts/005-kbybs_tp8_baseline.txt)
- [006-kbybs_tp8_kopt_pp8.txt](content/items/artifacts/006-kbybs_tp8_kopt_pp8.txt)
