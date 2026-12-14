# Environment (placeholder form)

This branch spans the whole campaign (2026-09-18 .. 10-28). Each evidence row in the README names its deployment;
they map onto the sets below. Child handoffs carry the exact per-run environment.

## Common
| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950, 288 GiB HBM) per node |
| amdgpu driver | 6.14.14 on some nodes, 6.16 on others (ROCm debug agent aborted perf runs on 6.16) |
| model | GLM-5.2 MXFP4 at `${MODEL_DIR}`; KV fp8_e4m3; DSA sparse attention (index_topk 2048) with indexer; MoE 256 routed experts; EAGLE (NextN) MTP |
| engine | SGLang PD disaggregation, KV transfer backend Mooncake (RDMA cross-node, HIP IPC same-node); PD router |
| bench | InferenceX AgentX closed loop, 3600 s scored; score = total tok/s per GPU over all P+D GPUs |
| acceptance | perf runs: `SGLANG_SIMULATE_ACC_LEN=3.61` (EAGLE 5/1/6) or `2.99` (EAGLE 3/1/4); correctness runs: unset |
| work dirs | `${WORK}`, runs in `${RUN_DIR}`, kits in `${KIT_DIR}` |

## Software generations
| period | image / code | used for |
|---|---|---|
| 2026-09-18 .. 09-23 | `${IMAGE}` = SGLang `0.5.19.dev20260917+ga9fb1c3238`-based ROCm image + DSA patch set | custom-AR garble bisect R01-R07, first real-acceptance run, P4D4/P8D8 sweeps, index_share workaround |
| 2026-10-09 .. 10-22 | `${IMAGE}` = SGLang v0.5.21-based (`0.5.21.dev20261008+g11b1fb21de`; sglang HEAD `9f5d8712` + image-local diff) + runtime overlays | index_share MAF localization and fix, prefill MAF R005, x128p errors |
| 2026-10-21 .. 10-23 | SGLang v0.5.22-based overlay `93034eba91` on a ROCm image with a Mooncake port (adopted DCP kit) | DP2 x DCP2 padding bugs, cancel-hang fix `c4eda0343e`, debug-agent abort, DP2 x DCP2 graph-mode garble |
| 2026-10-23 .. 10-28 | `${IMAGE}` = SGLang `0.5.22.dev20261018+g8dee3f6bdb`-based ROCm image + local patches (teammate 4+4 kit) | best-stack garble, overlap-off price runs llr44-llr48 |
| teammate runs | SGLang v0.5.19 / v0.5.20 / v0.5.22 upstream images and v0.5.21 / v0.5.22-based images | aggregated custom-AR root cause, QuickReduce hang, JIT grouped top-k gate, prefill MAF rate |

## Diagnostics
| tool | version / form |
|---|---|
| ROCm debug agent | rocm-debug-agent 2.1.0.70200 + rocm-dbgapi 0.77.4.70200 (shipped in the v0.5.21 image); lean mode env in README |
| kernel log | a container started with `--cap-add SYSLOG` (`dmesg -T`); the default exec shell lacked CAP_SYSLOG |
| hang capture | py-spy dump per scheduler process; rocgdb for active GPU dispatches (teammate) |
| ECC | `amd-smi metric --ecc` |

## Shapes
| shape | layout |
|---|---|
| cross-node 1P1D P4D4 (09-18) | `<prefill-node>` -> `<decode-node>`, TP4/DP4 DP attention both legs, EAGLE 5/1/6 decode only |
| same-node 1P1D P4D4 (10-09 .. 10-21) | one node: prefill GPU0-3, decode GPU4-7, TP4/DP4 DPA both legs |
| DCP kit (10-21 .. 10-22) | DP2 x DCP2 and DCP4 decode legs under PD |
| 4+4 (10-23 .. 10-28) | `<prefill-node>` GPU4-7: PP4 x TP1 prefill (chunk 8192) -> `<decode-node>` GPU4-7: TP4/DP4 DPA decode; EAGLE 3/1/4 on the best stack |
