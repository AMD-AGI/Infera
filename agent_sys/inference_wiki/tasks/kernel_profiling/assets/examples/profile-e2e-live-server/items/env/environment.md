# Environment (placeholder form)

| item | value |
|---|---|
| nodes | <prefill-node>, <decode-node>; 8x AMD MI355X (gfx950, 288 GiB HBM) each; 8 RDMA rails per node (ionic NICs, 400 Gb/s each) |
| PD shape | 4+4 GPUs per pair: prefill PP4 (TP1) or TP4/DPA4; decode TP4/DPA4 + EAGLE MTP (K5 or K3), one round with DCP4 decode |
| model | GLM-5.2 MXFP4 at `${MODEL_DIR}` |
| image | `${IMAGE}` = SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches (KF kernel overlay, Mooncake sender patches) |
| ROCm / torch | ROCm 7.2.0 (HIP runtime `libamdhip64.so` 7.2), torch 2.9.1+rocm7.2.0; kineto uses roctracer on this build; `rocpd` and `roctx` Python packages present under the ROCm site-packages (not on the venv path) |
| profilers | torch.profiler via SGLang `/start_profile`; rocprofiler-sdk / rocprofv3 1.1.0 (attach mode wrote nothing); py-spy in the image; ROCm debug agent `librocm-debug-agent.so.2` |
| kernel driver | amdgpu 6.16 (the debug agent aborted a prefill scheduler there: `os_queue_packet_id`) |
| KV transfer | Mooncake transfer engine over RDMA (cross-node); HIP IPC copies (same-node phase) |
| client | InferenceX AgentX trace replay (aiperf), C80-C104, "Phase profiling" phase used as the steady window |
| acceptance | simulated (`SGLANG_SIMULATE_ACC_LEN` 3.61 or 2.99): throughput only, never correctness |
| work dirs | `${WORK}` (traces copied out of the containers with `docker cp`), `${KIT_DIR}` (run kit) |
