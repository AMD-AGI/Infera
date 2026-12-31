# Environment (placeholder form)

This node is a delivery method used across the whole campaign (2026-09-18 .. 2026-10-28). The rows of the README
come from four engine generations; each is an `${IMAGE}` (SGLang-based ROCm image + local patches) identified by its
in-image commits, not by its tag.

## Hardware / topology
- AMD Instinct MI355X (gfx950), 8 GPUs per node, one ionic RDMA NIC per GPU (rail i <-> GPU i).
- v0.5.21 mount work: same-node 1P1D P4D4 on one `<tuning-node>` (prefill GPU0-3, decode GPU4-7), TP4/DP4
  DP-attention on both legs, fp8_e4m3 KV, Mooncake KV transfer.
- DCP overlay work: same-node 1P1D (prefill TP4/DPA4, decode TP4/EP4 DP1 + `--dcp-size 4`) on pool nodes `<node-A>`,
  `<node-B>`.
- Best-stack phase: cross-node `<prefill-node> -> <decode-node>` with a teammate's 2P1D kit (4+4 shape).

## Software per phase
| phase | `${IMAGE}` base (upstream) | in-image engine | delivery used |
|---|---|---|---|
| v0.5.19 (2026-09-18) | `lmsysorg/sglang-rocm` v0.5.19 nightly 20260917 + 7 DSA patches baked | SGLang `0.5.19.dev20260917` | thin layer + idempotent applier (NextN fix) |
| v0.5.21 (2026-10-09..10-22) | `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008` + Mooncake PR #4340 port | SGLang `0.5.21.dev20261008+g11b1fb21de` (image ID prefix `9d755dd6` on most nodes) | single-file read-only mounts from a TSV, role-scoped TSVs |
| v0.5.22 DCP (2026-10-21/22) | `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` + Mooncake PR #4340 port (image ID `sha256:5b6565ef...`) | in-image SGLang `0.5.22.dev20261020+geae134d61f`, aiter `0.1.25.dev178+g2bb549102`, triton `3.7.0+amd.rocm7.2.0`, torch `2.9.1+rocm7.2.0`, ROCm 7.2.0 | whole-tree read-only overlay: SGLang `fda84f80b7` + PR #44322 merge + local commits (tree `93034eba91`) |
| best stack (2026-10-23..10-28) | image built from Infera `fdbafb60` `deploy/docker/Dockerfile.sglang` (SGLang v0.5.22-based; S01 noblock and S02 absorb-BMM workarounds baked) | as baked | kit hooks I07 on `${KIT_DIR}` (Infera release v0.3.1 + [the kit patch of gap-analysis-vs-reference](../../../gap-analysis-vs-reference/items/code/sglang_2p1d_glm5.2.reference-kit.patch), derived from Infera `06796e13`, + its PP4 diff) |

## Paths (placeholders)
- `${KIT_DIR}/mounts-v0521/src/` - the mounted replacement files, one `<file>.orig` sha256 per image file.
- `${WORK}/image-<id>/sglang` - the extracted package tree of the image the mounts are diffed against.
- `${WORK}/src/sglang-<sha>/python/sglang` - one overlay directory per commit sha.
- `${KIT_DIR}/overlay` - the decode kernel overlay (best stack), mounted via `DECODE_MOUNT_EXTRA`.
- Container package root: `/sgl-workspace/sglang/python/sglang` (sglang-rocm images).
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}`. Benchmark: InferenceX AgentX, simulated MTP acceptance (correctness waived).

## Upstream references
- SGLang PR #46820 (metrics send non-blocking, ready for review 2026-10-27), issue #46829 (ROCm absorb-BMM abort at M=256),
  PR #45483 (eager-runner idle attention metadata; closed 2026-10-27 as a duplicate of the open sglang #45156), PR #45484 (offloader `is_shuffled` carry), PR #44322 (merged into the
  DCP overlay base), PR #42553 (GTT HiCache, in the v0.5.22 base).
- Mooncake PR #4340 (HIP IPC sub-allocation relocation) ported into the v0.5.21 and v0.5.22 images.
- srt-slurm Draft #630 (infera frontend), Infera #222 (external `--kv-events-config` ports) - public-harness plan.
