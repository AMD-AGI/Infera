# DeepSeek-V4.1-Flash from a live profile to KernelForge

**Tags** `scope:di` `goal:max-tput` `kind:index` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:mhc` `main-kernel:fp8-gemm` `main-kernel:routed-moe` `stage:d` `bottleneck:kernel` `method:profiling` `method:workset` `method:kernel-forge`

The recorded SGLang DeepSeek-V4.1-Flash work uses a live AgentX C320 PD
profile, same-node decode-step comparisons and worksets derived from real
dispatch. The kernel tags name the implementations exercised in those
records. The model card describes the model's CSA2, SWA and routed experts.
[DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

| Step | Start with the original evidence |
| --- | --- |
| Identify the binding phase and check capture coverage | [Calibrated graph-on C320 profile](../../../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md) and the [scope of live versus in-process validation](../../../../../utils/forge-readiness.md#deepseek-v41-validation-chain). |
| Screen the suspected cost at relevant batch and sequence lengths | [Decode-bench port and in-process comparison](../../../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md). |
| Recover dispatched shapes, layouts and real expert routing | [Operator worksets](../../../../../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md) and the [GEMM table readout](../../../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md). |
| Remeasure the candidate in the process and the live service | [KernelForge run and serving comparisons](../../../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md). Keep the per-op, in-process and serving controls separate. |
| Verify registration, active dispatch and later AKLR results | [AKLR integration and December 10 follow-up](../../../../../utils/forge-readiness.md#december-10-aklr-follow-up). |

From the Infera checkout, open the graph decisions by the current gap in
the evidence. Following an edge to a source is useful even when a replay
needs the original image or independently captured tensors.

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:deepseek-v4-1-flash
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:deepseek-v4-1-flash --tag bottleneck:kernel
python3 agent_sys/inference_wiki/utils/route.py handoff dsv41-decode-kf-campaign
```

[Named cross-layout comparisons](../../paths/other-attempts.md#deepseek-v41-forge)
record the candidate controls, exclusions and measured operating points.
