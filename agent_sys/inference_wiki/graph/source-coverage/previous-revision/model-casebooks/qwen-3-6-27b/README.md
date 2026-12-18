# Qwen3.6-27B profiling and vocabulary softmax

**Tags** `scope:aggregated` `goal:max-tput` `kind:index` `model:qwen-3-6-27b` `engine:sglang` `hardware:mi300x` `attention:gated-deltanet` `attention:gated-attention` `moe:none` `main-kernel:hipblaslt-gemm` `main-kernel:recurrent-gated-delta-rule` `main-kernel:vocab-softmax` `stage:p` `stage:d` `method:profiling` `method:kernel-forge`

These public examples use a colocated SGLang deployment of the dense
Qwen3.6-27B model. The profiler ranks GPU work, including hipBLASLt GEMM
and the recurrent gated delta rule. The separate Forge example uses
vocabulary softmax to exercise the workflow with a named incumbent.
[Qwen model card](https://huggingface.co/Qwen/Qwen3.6-27B)

- [Deployment fixture](../../../../../../examples/02a_sglang_serve_qwen36/README.md) builds the service kit.
- [Bounded profiler-on/off comparison](profiling.md) records the effect of instrumentation and the attributable kernels.
- [One-operator KernelForge example](kernel-forge.md) exercises the workset and promotion gates.

Use the [decision graph](../../../../README.md) to apply these protocols
in a new layout. From the Infera checkout:

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag bottleneck:kernel
python3 agent_sys/inference_wiki/utils/route.py candidates --tag bottleneck:kernel
```
