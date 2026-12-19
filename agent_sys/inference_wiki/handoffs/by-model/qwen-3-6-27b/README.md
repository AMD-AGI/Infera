# Qwen3.6-27B public procedure references

**Tags** `kind:index` `model:qwen-3-6-27b` `attention:gated-deltanet` `attention:gated-attention` `moe:none`

Infera provides colocated SGLang deployment and profiling examples for
this dense model. Open their checked-in procedures and example contracts
for the original fixture and execution requirements.

- [Deployment fixture](../../../../examples/02a_sglang_serve_qwen36/README.md)
- [Profiling fixture](../../../../examples/02b_profiling_qwen36/README.md)
- [KernelForge task](../../../tasks/kf_kernel_optimization/README.md)

The public procedures can inform reusable Task execution on another model.
Use the [shared graph](../../../README.md#find-candidate-solutions) for applicable candidate
causes and source-qualified solutions.

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag bottleneck:kernel
python3 agent_sys/inference_wiki/utils/route.py candidates --tag bottleneck:kernel
```
