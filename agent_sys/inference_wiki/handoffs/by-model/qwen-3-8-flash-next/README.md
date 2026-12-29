# Qwen3.8-Flash-Next evidence

**Tags** `kind:index` `model:qwen-3-8-flash-next` `attention:gated-deltanet` `attention:qsa` `moe:routed` `hardware:mi455x`

These Handoffs come from one AgentX throughput campaign on AMD Instinct
MI455X. The model combines Gated DeltaNet and Qwen Sparse Attention (QSA)
layers with routed experts. Each server was one aggregated SGLang TP1
instance on one MI455X GPU. Timing runs used the InferenceX AgentX FAST
protocol (1,200 s window, one warmup per lane) with simulated MTP
acceptance 2.32 and are not comparable with official 3,600 s results.
The ten optimization Handoffs name the real-acceptance gate behind each
result and the stack it covered; the four diagnostic and measurement
Handoffs make no correctness claim.

- [All Qwen3.8-Flash-Next Handoffs](../../INDEX.md#qwen-3-8-flash-next)

## Stability and admission

- [Admission-192 GPU fault and the QSA continuation-cut alignment fix](../../qwen-3-8-flash-next/pdx-qwen38-qsa-cut-alignment-fix/README.md)
- [HiCache 450 GB crash at a host-registration chunk boundary](../../qwen-3-8-flash-next/pdx-qwen38-hicache-host-register-chunk/README.md)
- [Admission-cap binding diagnosis at c192](../../qwen-3-8-flash-next/pdx-qwen38-baseline-sweep/README.md)
- [SGLang serving binding stage per client-concurrency regime](../../qwen-3-8-flash-next/pdx-qwen38-concurrency-c384/README.md)

## Cache and memory

- [Hybrid cache checkpoint level 3 against stranded prefix KV](../../qwen-3-8-flash-next/pdx-qwen38-checkpoint-level3/README.md)
- [Host-only Mamba radix checkpoints with a ROCm producer fence](../../qwen-3-8-flash-next/pdx-qwen38-host-only-mamba-ckpt/README.md)
- [FP8 QSA indexer cache adds 3.0 % device KV](../../qwen-3-8-flash-next/pdx-qwen38-fp8-qsa-indexer/README.md)
- [Per-GPU host-memory budget and the host pool that binds](../../qwen-3-8-flash-next/pdx-qwen38-host-pool-split-dram-cap/README.md)

## Scheduling

- [Prefill-decode interval 8 against 6 under shortest-prefill-first](../../qwen-3-8-flash-next/pdx-qwen38-spf-pdi-scheduling/README.md)
- [Shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse](../../qwen-3-8-flash-next/pdx-qwen38-spf-rank-reuse/README.md)

## Kernels and fork stacks

- [Hyper-connection mix threshold 256 for decode rows](../../qwen-3-8-flash-next/pdx-qwen38-hc-mix-threshold/README.md)
- [KernelForge decode kernels on the SGLang fork head](../../qwen-3-8-flash-next/pdx-qwen38-forge-kernels/README.md)
- [SGLang and aiter fork round-3 kernels adopted on one MI455X](../../qwen-3-8-flash-next/pdx-qwen38-fork-stack-adoption/README.md)

## Measurement

- [AgentX FAST A/B readout protocol with noise, two-signal and KFD-eviction controls](../../qwen-3-8-flash-next/pdx-qwen38-ab-readout-protocol/README.md)

## Graph lookup

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:qwen-3-8-flash-next --tag hardware:mi455x
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:qwen-3-8-flash-next --tag hardware:mi455x
```
