# DeepSeek-V4.1 decode validated KernelForge operator improvements

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:kernel-forge` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Independent positive workset benchmark results with exact sealed reference gates; retain observed operator improvement at measured graph buckets and numerical-reference scope.

## Run and environment

The MI355X experiments use sealed small and medium decode worksets from the SGLang PD C320 study. The round-2 integration comparisons use matched B32 in-process steps.

## Results

Round 3 source measured mHC 2.0432x/2.0309x and indexer 1.3409x/1.4068x for S/M bins. Retained round-2 records satisfy correctness and above-noise gates.

[Selected measured evidence](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/items/result/summary.json).

The qualified in-process bundles preserve matched B32 reference/candidate steps of 33.284→32.221 ms (round 1), 33.315→31.797 ms (round 2 three-op), and 33.373→31.475 ms (round 2 six-op). In B32 leave-one-out measurements retaining the round-2 GEMM and MoE contributed 0.561 and 0.189 ms respectively; the source's four-run incumbent variation was 0.122 ms. These are tested bundle contributions, within their exact graph bucket and sealed reference gates. Independent serving qualification and the actual image are separate. The later round-3 MX_QK sparse-MLA head passed small-pool checks but failed on production-sized (>2 GiB) KV pools and could alter MoE routing. The later whole-step and omission timings lack a corrected paired comparison; the independent round-3 mHC and indexer worksets remain qualified.

## Reproduction

Use [the recorded procedure](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/items/command) in the recorded environment.

## Limitations

Qualify each exact kernel, shape, engagement gate and target image. The measurements support operator scope; serving effectiveness has a separate qualification.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)
