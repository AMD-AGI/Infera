# Environment (placeholder form)

The pitfall and method were observed across the whole campaign (before 2026-09-18 .. 2026-10-28). Rows in the
README come from these setups.

## Hardware / nodes
- AMD MI355X (gfx950), 8 GPUs per node, 8 ionic 400 Gb/s RDMA NICs (one rail per GPU), 2x 64-core EPYC, 2.7 TiB RAM.
- Cross-node PD: <prefill-node> -> <decode-node>. Same-node PD: one <tuning-node> (prefill GPU0-3, decode GPU4-7).
- Several short-lived pool nodes <node-A>, <node-B>, ... used for single rounds; two node pools differed in host
  kernel / amdgpu driver: `6.8.0-107-generic` / amdgpu 6.14.14 vs `6.8.12-322` (vendor build) / amdgpu 6.16.13.
- Docker 29.6.1 with the legacy overlay2 image store on some nodes, docker 29.6.2 with the containerd image store
  (`io.containerd.snapshotter.v1`, overlayfs) on others. Docker root on local NVMe.

## Software (${IMAGE} generations; tags withheld, identified by in-image commits)
| generation | upstream base | in-image sglang | other components | notes |
|---|---|---|---|---|
| v0.5.18-era (earlier campaign) | - | intended `c29bd17` (sglang) / `b02ab81` (aiter), drifted to `402df1e` / `2c71811` | - | tag-drift case, second-hand |
| v0.5.19-based | `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917` | `0.5.19.dev20260917+ga9fb1c3238` | aiter `4ad99832` (`-dirty` in the base), triton 3.7.0 | + thin layers (NextN fusion fix, upstream PR #37152) |
| v0.5.21-based | `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008` | `0.5.21.dev20261008+g11b1fb21de`; actual tree HEAD `9f5d8712` + 353-line local diff | Mooncake built from `faae8dd4` (+ PR #4340 HIP IPC offset path); loaded engine `.so` hash recorded per build | per-node IDs `9d755dd6` / `e8e2838f` / `9872bbda` |
| v0.5.22-based | `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` (registry digest `sha256:8f7d8034...a7be286`, checked 2026-10-28) | `0.5.22.dev20261018+g8dee3f6bdb`, image tree `e9b22a0818` | built from Infera `fdbafb60` `deploy/docker/Dockerfile.sglang`; Mooncake `faae8dd4` + two RDMA patches baked | rebuilt ID `f69f49e3` differs from the teammate's build |

- ROCm 7.2 (rocm-core 7.2.0-43) in all v0.5.19/v0.5.21 images, with byte-identical `libamdhip64` / `libhsa-runtime64`.
- Model: GLM-5.2 MXFP4 at ${MODEL_DIR}. Benchmark: InferenceX AgentX (`918524ff`), 3600 s, simulated MTP acceptance.
- Caches: aiter JIT cache under `${WORK}/cache/<node-key>/aiter/<role>/<image-id>`, triton under
  `${WORK}/cache/<node-key>/triton/<role>`; image tars staged under ${WORK} (zstd, ~23.5 GB for the v0.5.21 image).

## Build-side settings relevant to this node
- Build ARGs that must be forwarded: engine and aiter commits (`SGLANG_SHA`, `AITER_SHA` in the earlier harness),
  `SGLANG_BASE_IMAGE` (pin by digest), `MOONCAKE_GIT_REF`, `BUILD_MOONCAKE=1`, `REQUIRE_MOONCAKE_CROSS_HOST_ROUTING=1`.
- Harness pin: `EXPECTED_IMAGE_ID` per node (node -> ID case map; mismatch or empty refuses launch).
