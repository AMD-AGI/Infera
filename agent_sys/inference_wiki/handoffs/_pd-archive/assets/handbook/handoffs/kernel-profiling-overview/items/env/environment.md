# Environment (placeholder form)

This overview aggregates the environments of its children; each child's `items/env/environment.md` is authoritative
for its own runs.

| item | value |
|---|---|
| hardware | 8x AMD MI355X (gfx950, 288 GiB HBM) per node: <bench-node> (offline bench), <prefill-node> and <decode-node> (live PD) |
| model | GLM-5.2 MXFP4 at `${MODEL_DIR}`: MoE (257 routed experts, top-8 + 1 fused shared), DSA sparse MLA with indexer, MTP/EAGLE draft |
| offline bench engine | `${IMAGE}` = SGLang 402df1e1-based ROCm image (AITER 2c71811b), later ported to SGLang a9fb1c3238 (v0.5.19) for the decode-side shapes instance |
| live engine | `${IMAGE}` = SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches (kernel overlay, Mooncake sender patches) |
| ROCm / runtime | ROCm 7.2.0, HIP runtime `libamdhip64.so` 7.2 (CLR tag rocm-7.2.0 read for flags), amdgpu 6.16 kernel driver on the live nodes |
| torch / profilers | torch 2.9.1+rocm7.2.0 (Kineto through roctracer), rocprofiler-sdk / rocprofv3 1.1.0 (no `--hip-graph-trace`), `rocpd` + `roctx` Python packages under the ROCm site-packages, py-spy, ROCm debug agent |
| acceptance | simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 offline and early live runs, 2.99 later live runs): speed only, never correctness |
| work dirs | `${WORK}` (bench iterations, traces copied out with `docker cp`), `${KIT_DIR}` (live run kit) |
