# DeepSeek-V4.1 Flash C320 AKLR qualified operator workloads

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `engine:sglang` `hardware:mi355x` `main-kernel:dsa-indexer` `main-kernel:fp8-gemm` `main-kernel:mhc` `main-kernel:routed-moe` `main-kernel:sparse-mla` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d` `goal:reduce-tpot`

**Primary evidence** [Published evidence projection](content/README.md)

**Producing task** [decode-kernel-optimization](../../../workflows/decode-kernel-optimization/README.md)

## Purpose

Native AKLR publication and qualification of positive workload Points. Each operator retains its public PR and recorded revision.

## Run and environment

The source maps SGLang C320 decode worksets to 14 AKLR tables across five PRs. The reported measurements run at the native operator ABI with the per-Point accuracy gate and 1.05× speedup threshold.

## Results

- [mHC boundary + norm (deepseek_v4_hc_boundary_norm_mxfp8@1.0) #510](https://github.com/AMD-AGI/AKLR/pull/510) — 21 of 21 workloads meet the 1.05x bar, reviewed head d42d333a2.
- [MXFP8 linears (mxfp8_linear@1.0, 5 shapes) #511](https://github.com/AMD-AGI/AKLR/pull/511) — 112 of 118 workloads meet the 1.05x bar, reviewed head 678b433a6.
- [sparse MLA decode (dsv4_sparse_decode@1.0, 4 schemas) #512](https://github.com/AMD-AGI/AKLR/pull/512) — 83 of 84 workloads meet the 1.05x bar, reviewed head a57107bff.
- [routed MoE experts at EP4 (fused_moe@1.0) #513](https://github.com/AMD-AGI/AKLR/pull/513) — 2 of 21 workloads meet the 1.05x bar, reviewed head 8efcfe21e.
- [low-ratio DSA indexer (dsv4_indexer_{plain,source,reindex}_verify@1.0) #514](https://github.com/AMD-AGI/AKLR/pull/514) — 63 of 63 workloads meet the 1.05x bar, reviewed head 4021d9978.

[Selected native workload Points](content/items/result/qualified-points/) contain the 281 source `accuracy: passed` rows meeting the 1.05× operator bar, with native contract, exact axes, measured timing and speedup. The source code digests identify the tested kernel snapshots; the stripped data cannot be used as a deployed measured registry.

[Selected measured evidence](content/items/text.json).

## Reproduction

Use the producing Workflow and the recorded source configuration to reconstruct the measurement.

## Limitations

Use the exact route ABI and numerical contract of qualified Points. Serving integration and end-to-end correctness require separate qualification.

## Evidence

- [Source projection](content/README.md)
