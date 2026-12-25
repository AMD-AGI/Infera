# Environment (placeholder form)

## Hardware
- GPU nodes: 8x AMD Instinct MI355X (gfx950) per node; GPUs 0-3 on NUMA node 0, GPUs 4-7 on NUMA node 1.
- RDMA: 8 ionic 400 Gb/s NICs per node, one rail per GPU (GPU n <-> ionic_n NUMA-local); host GPUDirect provider
  `libionic.so` mounted into containers.
- Nodes were shared multi-tenant cluster nodes (<cluster>), allocated as hold jobs; other users' containers could
  appear on a node between rounds. PD shapes: same-node (<tuning-node>, prefill GPU0-3 / decode GPU4-7) and
  cross-node (<prefill-node> -> <decode-node>).
- Two driver classes met in the campaign:
  - amdgpu 6.14.14, kernel 6.8.0-107-generic: SDMA on, `DEBUG_AGENT=1` worked.
  - amdgpu 6.16.13, kernel 6.8.12-<vendor>, Ubuntu 24.04.5 LTS: needed `HSA_ENABLE_SDMA=0` and `DEBUG_AGENT=0`.
- Idle VRAM baseline: ~283-284 MiB per GPU (rocm-smi).

## Software
- ${IMAGE}: SGLang-based ROCm images + local patches, three generations: v0.5.19.dev20260917-based (2026-09),
  v0.5.21-based (sglang 0.5.21.dev, upstream commit `11b1fb21de`, ROCm 7.2.0) and a v0.5.22-based overlay (DCP).
  Image size ~66 GB (66.3 GB for the v0.5.19 image).
- KV transfer: Mooncake transfer engine (RDMA cross-node; HIP IPC same-node).
- Node tools: `rocm-smi` (`--showmeminfo vram`, `--showpids`, `--showdriverversion`, `--showproductname`),
  `amd-smi metric --ecc`, docker, `ss`, `df`, `findmnt`, `systemctl`.
- Repo tools (bench/glm5p2_pd): `check_nodes.sh` (ssh, docker, idle GPUs, leftover prefill/decode/router/etcd
  containers), `preflight.sh` (runs `python3 -m infera.tools.preflight --network --mooncake` in ${IMAGE} on >= 2
  nodes; mounts the host GPUDirect provider only if `HOST_RDMA_LIB` is exported), `tools/wait_healthy.py` (docker
  inspect + container log on failure), `eval/smoke.py` (health, workers, chat, tool call, 24-request burst),
  `eval/long_context.sh` (250k tokens), `eval/gsm8k.sh`.

## Paths (placeholders)
- ${WORK}: your own work directory (node-local run dir under it on nodes whose shared filesystem is read-only).
- ${MODEL_DIR}: model weights (read-only mount).
- ${RUN_DIR}: per-round output.
- <docker-root>: the node's docker data root (a separate nvme mount on these nodes).
