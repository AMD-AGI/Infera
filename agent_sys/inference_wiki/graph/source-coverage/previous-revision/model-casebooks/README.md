# Worked examples by model

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:reproduction`

| Model | What you can inspect or run |
| --- | --- |
| [GLM-5.2](glm52/README.md) | Follow separated prefill and decode, workload and layout changes, KV and routing, decode kernels, and the original tuning history. |
| [Muse Spark Open](muse-spark-open/README.md) | Reconstruct the SGLang and vLLM cache and host-side operating points, then generate a [Web report](muse-spark-open/web-report.md) from the checked comparison. |
| [DeepSeek-V4.1-Flash](deepseek-v4-1-flash/README.md) | Follow the recorded live profile, in-process comparisons, real-input worksets, Forge, serving A/B and AKLR. |
| [Qwen3.6-27B](qwen-3-6-27b/README.md) | Run the public colocated deployment, profiler-on/off comparison and single-operator Forge examples with their original boundaries. |

Start from a model page or find a case from the Infera checkout with the
same [tags](../../../../tags.md) used on its examples. Add both attention and kernel
constraints when you need a comparable dispatch path.

```sh
python3 agent_sys/inference_wiki/utils/find.py kind:example model:glm-5-2 attention:dsa
python3 agent_sys/inference_wiki/utils/find.py kind:example model:deepseek-v4-1-flash main-kernel:sparse-mla
```

Each model page has entry points into the [decision graph](../../../README.md).
The executables and recorded artifacts stay with their
[task packages](../../../../tasks/README.md) and [handoffs](../../../../handoffs/README.md).
