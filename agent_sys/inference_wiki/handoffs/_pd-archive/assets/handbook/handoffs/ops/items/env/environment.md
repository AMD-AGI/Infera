# Environment (placeholder form)

## Hardware
- GPU nodes: 8x AMD Instinct MI355X (gfx950) per node, GPUs 0-3 on NUMA node 0 and 4-7 on NUMA node 1.
- Idle VRAM floor: 297,766,912 B (~284 MiB) per GPU after all KFD processes exit (driver/firmware reserve).
- RDMA: 8 ionic 400 Gb/s NICs per node, one rail per GPU (GPU n <-> NIC n, NUMA-local).
- Host memory: large enough for pinned HiCache host pools of 250-500 GB per prefill rank (up to ~1.7-2.2 TB per node).
- Disks: node-local nvme (docker data root and node-local run output) plus a shared NFS work area with a per-user
  quota; on some nodes the NFS mount was read-only; root squash on the NFS export.
- Shapes run: same-node (<tuning-node>: prefill GPU0-3, decode GPU4-7) and cross-node (<prefill-node> -> <decode-node>).

## Software
- Two node driver classes: amdgpu 6.14.14 with kernel 6.8.0 (SDMA on, debug agent OK) and amdgpu 6.16.13 with kernel
  6.8.12 (needed `HSA_ENABLE_SDMA=0` and `DEBUG_AGENT=0`; see child `node-preflight`).
- ${IMAGE}: SGLang-based ROCm images + local patches in three generations: v0.5.19-based (2026-09), v0.5.21-based
  (sglang main 11b1fb21de, ROCm 7.2.0, Triton 3.7.0) and a v0.5.22-based read-only source overlay (DCP work);
  ~66 GB per image; images moved between nodes by `docker save | docker load` (re-IDs per node).
- KV transfer: Mooncake transfer engine (RDMA cross-node, HIP IPC same-node). JIT: aiter and Triton caches.
- Node tools used by the gates: `rocm-smi --showmeminfo vram --json`, `rocm-smi --showpids`, `amd-smi metric --ecc`,
  `docker ps/inspect/top`, `ss -ltnp`, `df`, `findmnt`, `ps -eo stat,wchan`, `py-spy`.
- Scheduler: Slurm on a shared multi-tenant cluster (<cluster>); hold jobs + docker on the allocated node; some
  partitions preemptible (cancel after a 20 min exempt window) with a 24 h MaxWall.
- Login hosts (<login-host>) evict processes above ~4 GB; long drivers ran detached on the compute node.

## Paths (placeholders)
- ${WORK}: your own work directory (owner-tagged); node-local run output under it.
- ${RUN_DIR}: per-round output; ${KIT_DIR}: the harness / kit; ${MODEL_DIR}: weights (read-only mount);
  ${HICACHE_DIR}: host cache files if file-backed.
- ${OWNER_TAG}: the string every container, directory and file you create carries.
