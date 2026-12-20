# Environment (placeholder form)

## Hardware (v0.5.21 migration, phase 1-2)
- One node `<tuning-node>`: 8 x AMD Instinct MI355X (gfx950), 2 x AMD EPYC 9575F 64-core, 2.7 TiB RAM,
  Ubuntu 24.04.4, kernel 6.8, amdgpu 6.14.14.
- Roles on the one node: prefill = GPU0-3, decode = GPU4-7, router + etcd on the same host.
- KV transfer: Mooncake over XGMI via HIP IPC; the RDMA device filter matches nothing ("Found 0 HCAs"), no NIC used.
- Kernel knobs read on the node: `kernel.numa_balancing=0`, THP never, `pid_max=4194304`, ephemeral ports 32768-60999.
- The cluster's docker authorization plugin denies `docker run --pid=host`; a second node without that plugin allowed it.
- A second node `<node-B>` was used for v0.5.19 sanity runs and the no-model repros.

## Software
- `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches:
  - base `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008`
    (digest `sha256:6c2c0b0e2afed9924d6f3bd621c554e83e6ffd37a1bf559f900cfbda7eb763ef`);
  - sglang `0.5.21.dev20261008+g11b1fb21de` (tree `9f5d8712`), sglang-kernel 0.4.9;
  - aiter `0.1.23.dev183+ge7d2453f2` (`AITER_COMMIT=e7d2453f25e5aaeea72a3a40b284ba453e026624`);
  - torch `2.9.1+rocm7.2.0`, HIP 7.2.26015, triton 3.7.0, ROCm 7.2.0;
  - Mooncake `faae8dd4a6309c3ecd47e0721a83b0250d686fa2` + hand-rebased port of Mooncake PR #4340 (head `e8062249`);
  - GLM-5.2 DSA patches re-cut for v0.5.21; sglang #32196, #41395, #41756, #37152 dropped (upstream);
  - HIP/ROCr libraries byte-identical to the v0.5.19 image (checked by hash).
- Runtime mounts (read-only, both legs): KV-metrics non-blocking send, absorb-BMM default config (see `items/code/`),
  and a diagnostic Mooncake registration log (REGBASE, removable).
- Reference: SGLang v0.5.19-based ROCm image + local patches (same recipe family).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`, 256 routed experts, DSA attention, NextN MTP), served unmodified.
- Bench: AgentX via InferenceX `918524ff`, dataset `semianalysisai/cc-traces-weka-062126`, full mode 3600 s,
  warm-up 10 per lane, concurrency 40 / 44.

## Engine shape (common to E1 / E2)
- Both legs TP4 / DP4 DP attention, EP1, KV fp8_e4m3, triton DSA prefill and decode backends,
  `SGLANG_OPT_USE_TOPK_V2=false`.
- Decode: EAGLE 5 steps / topk 1 / 6 draft tokens, `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated acceptance),
  `--disable-custom-all-reduce`, `index_share_for_mtp_iteration=false`.
- Prefill: HiCache (E1 ratio 1.5 ~154 GB/rank; E2 450 GB/rank + `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`).
- Containers: `--network host --ipc host`, private PID namespace per container, decode PIDs offset by 30000,
  fixed ports < 30000, role-scoped `HSA_NO_SCRATCH_RECLAIM` (prefill 0, decode 1).

## v0.5.22 phase
- PD example kit (Infera PR #210): base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`.
- Our DCP work: base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` + Mooncake PR #4340 in `${IMAGE}`,
  sglang overlay = `git archive` of `python/` from upstream `fda84f80b7` + PR #44322 merge + local commits,
  mounted read-only over the image's sglang package on both legs. In-image: sglang `0.5.22.dev20261020+geae134d61f`,
  aiter `0.1.25.dev178`, triton 3.7.0, torch `2.9.1+rocm7.2.0`, sglang-kernel 0.4.10, ROCm 7.2.0.
