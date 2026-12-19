# Environment (placeholder form)

## Hardware
- AMD MI355X nodes, 8 GPUs each (288 GB HBM per GPU), 8 RDMA NICs per node.
- Host DRAM per node 2.7-2.9 TB (one audited node: 2,751.8 GiB, no swap). This is the ceiling for the pinned host
  KV pool plus the indexer pool plus every other process.
- `kernel.numa_balancing=0`, THP `madvise` / `never` on the nodes where PR #42553 was validated.
- GTT aperture (ROCm pinned allocations through `hipHostMalloc`): 1,477,361,647,616 B = MemTotal/2, shared by all
  ranks of the node.

## Shapes used in this branch
- Same-node 1P1D P4D4 on `<node-A>`: prefill GPUs 0-3, decode GPUs 4-7, TP4 / DP-attention 4 on both legs, KV over
  Mooncake HIP IPC (XGMI). Prefill HiCache per DP rank (4 pools).
- Cross-node P4D4 and 4+4 (`<prefill-node>` -> `<decode-node>`, KV over Mooncake RDMA): 4+4 = one prefill instance
  TP1 x PP4 (one HiCache pool per PP rank) and decode TP4 / DPA4 (or DCP4).
- P8D8 1P1D (TP8 / DP8 DPA both legs) and 2P1D (teammate, another cluster).

## Software
- `${IMAGE}` = SGLang-based ROCm image + local patches; three generations used:
  - SGLang 0.5.19.dev20260917 (+ga9fb1c3238) with a thin HiCache layer carrying sglang PR #37152;
  - SGLang 0.5.21.dev20261008 (+g11b1fb21de), Mooncake transfer engine;
  - SGLang v0.5.22-based (4+4 kit, final stack llr37), with a local ROCm staged write-back patch for HiCache.
- Runtime mounts used in this branch (prefill only): PR #42553 version of `mem_cache/memory_pool_host` common module
  (GTT path), the E1 `unified_radix_cache.py` patch (child handoff).
- Benchmark: InferenceX AgentX scenario through aiperf, `--benchmark-duration 3600`, warm-stack protocol (A1 fresh,
  A2 after two `/flush_cache` calls), server `/metrics` sampled from prefill, decode and router.
- MTP acceptance simulated (`SGLANG_SIMULATE_ACC_LEN=3.61` on the v0.5.19 / v0.5.21 stacks, `SIM_ACCEPT_LEN=2.99` on the
  4+4 kit) - throughput only, no correctness claim.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: MoE (256 routed experts), MLA latent KV in fp8_e4m3 (576 B per token per layer,
  78 layers), DSA sparse attention with an indexer (separate host pool: 10,296 B/token), MTP draft.
- Host KV bytes per token: 44,928 B on a DP-attention rank (78 x 576 B); 11,520 B on a PP4 rank (20 x 576 B).

## Prefill HiCache flags as run
- v0.5.19 / early v0.5.21: `--enable-hierarchical-cache --hicache-ratio 1.5 --hicache-write-policy write_through
  --hicache-io-backend kernel --hicache-mem-layout page_first` (ratio 1.5 = 153.81 GB / 3,423,488 tokens per rank).
- v0.5.21 best same-node recipe (e2g / q1): `--hicache-size 450` (ratio still on the command line),
  `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, write_through, kernel, page_first.
- Cross-node v0.5.21 stacks (10-20 / 10-21): GTT path `HSA_USERPTR_FOR_PAGED_MEM=0` + PR #42553, `--hicache-size 260`.
- Final 4+4 stack (llr37): 250 GB per PP rank, ratio 1.5, `write_back`, `kernel`, `page_first`, host-register chunk
  512 GB.

## Upstream references
- sglang PRs #37152 (ROCm HiCache JIT widening, open), #42553 (GTT host pool; recorded as merged in the 10-27 patch
  inventory), #28534 (staged write-back HIP gate, merged, does not cover the DSA pool), #35043 (unify the gate, open),
  #35233 (ROCm registered-host pointer-alias fix, merged; supersedes our earlier closed #33968; whether it also removes
  the chunked-registration fault described here was not checked).
- Infera PR #209 (another team's ATOM PD kit with a Mooncake Store CPU tier).
- InferenceX #4045 / #4308 (AgentX DRAM budget: 1,499 GB per 4-GPU MI355X server at dram-utilization 1.0), #4506 /
  #2490 (teardown wait for GPU memory, max 15 min).
