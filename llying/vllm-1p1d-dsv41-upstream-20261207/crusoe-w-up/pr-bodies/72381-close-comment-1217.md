Closing this: we could not measure a gain from it.

- Same-node A/B/A on MI355X (DeepSeek-V4.1-Flash, DP2, `vllm/vllm-openai-rocm:nightly-44d15cc43`): prefill +1.0%, decode −0.5%, decode at concurrency 512 −2.1%, all within the drift between the two runs without the PR.
- The reason is likely the runtime: HIP now treats all streams as normal priority by default (`DEBUG_HIP_IGNORE_STREAM_PRIORITY` defaults to true since ROCm/rocm-systems#8485). In our probe, a torch stream created with high priority got a normal-priority hardware queue.
