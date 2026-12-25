# DeepSeek-V4.1 corrected sparse MLA MX_QK production-pool integration

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:reduce-tpot` `stage:d` `bottleneck:kernel` `method:kernel-forge` `main-kernel:sparse-mla`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Reintegrate the corrected exact64 sparse MLA path and validate production pool size, actual kernel engagement and routing quality.

## Run and environment

2026-12-09/10, MI355X gfx950, SGLang 0.5.23 ROCm 10 image sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5, production-size compressed KV pool, rows 180/192/240. Original source `c02_exact64` patch is the corrected tested implementation.

[Recorded environment](content/items/env/environment.md).

## Results

The corrected idx4/c02_exact64 candidate passed all three repeats for rows 180/192/240 and page-size variants 64/128/256 on production-sized (>2 GiB) pools, in both plain and inverse-RoPE schemas. Minimum SQNR 36.03–36.69 dB (25 dB source floor); the unmodified MX-off reference was 51–53 dB. The corrected source median timings vs MX off: inverse-RoPE on/off 53.3/55.3, 53.9/56.1, 57.6/60.1 μs, and plain 48.2/50.4, 49.0/51.1, 51.8/54.2 μs (source reported 1.039–1.047×). A later independent phase-0 rerun gave comparable numerical gates and lower measured times on the corrected path. The serving routing guard (expert recorder on; simulated acceptance 3.51 with garbled output text in every arm) measured pooled normalized L1 to the AKLR-on reference of 0.0773 for the corrected overlay and 0.0491 for the same-pass MX-off control, with 83.1 and 86.7 effective experts/layer in round 1 (reference 87.3). The source found corrected-vs-MX-off E2E within noise; it calls the routing guard its only E2E accuracy signal and not a replacement for a real-acceptance evaluation.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use the retained two-line `c02_exact64.diff` against the exact recorded MX_QK source and run the retained `mxqk_check.py` at production-sized and small pools for both output schemas. Compare with the MX-off reference. In the live D-only overlay use verified module heads and active hits; capture matched expert-distribution windows and compare per-layer normalized route L1 and effective experts before any throughput promotion.

## Limitations

Qualified production-pool operator correction; the source SQNR criterion is not bitwise equality to MX-off. Do not publish the earlier small-pool-only broken MX_QK timing as native serving evidence. The corrected overlay and AKLR combination still have unresolved exact full-serving/per-route gates; no E2E uplift is claimed.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: phase0-qualified.md](content/items/result/phase0-qualified.md)
- [Retained source artifact: c02-exact64.diff](content/items/code/c02-exact64.diff)
- [Retained source artifact: mxqk-check.py](content/items/code/mxqk-check.py)
