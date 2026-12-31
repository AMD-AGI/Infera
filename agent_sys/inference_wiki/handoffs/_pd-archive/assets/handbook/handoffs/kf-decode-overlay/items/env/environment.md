# Environment (placeholder form)

## Hardware
- AMD Instinct MI355X (gfx950, 288 GB HBM per GPU), 8 per node.
- Cross-node series (ppda, llr): `<prefill-node> -> <decode-node>`, 4 GPUs used per node, KV over Mooncake RDMA
  (8 RDMA NICs registered, GID index 1).
- Same-node series (kfa/kfb, kda..kdg, kfc, ppdc1): one `<tuning-node>`, prefill GPU0-3, decode GPU4-7, KV over HIP IPC.

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches, the same on both legs.
  - llr series: sglang `0.5.22.dev20261018+g8dee3f6bdb`, launched by a teammate's 4+4 kit (the Infera PD
    example kit, i.e. release v0.3.1 + [the kit patch of gap-analysis-vs-reference](../../../gap-analysis-vs-reference/items/code/sglang_2p1d_glm5.2.reference-kit.patch)
    derived from Infera 06796e13, + the teammate's kit diff, which is not shipped) plus local decode-only hooks
    `DECODE_ENV_EXTRA` (space-separated K=V appended after the kit's default env, so it overrides) and
    `DECODE_MOUNT_EXTRA` (one `src:dst:ro` mount), and `DECODE_CUSTOM_AR`.
  - ppda / DCP / same-node series: SGLang DCP branch overlay commit `93034eba91` on a v0.5.22 base, our own harness
    (decode overlay mount via a mounts tsv, env via `DECODE_EXTRA_ENV`); `SGLANG_OPT_USE_TOPK_V2=false` was the
    harness default.
- Kernel overlay: `sitecustomize.py` + package `<owner>_kf/` (`__init__.py` dispatcher 454-555 lines depending on the
  version; candidate kernels `kf_sparse_mla.py`, `kf_indexer.py`, `kf_moe.py`, `kf_dcp_sparse.py`, `kf_dcp_indexer.py`,
  later `kf_fused_indexer.py`; ~8.7k lines total). Written against sglang v0.5.21 `11bfd868` signatures; used unchanged
  on v0.5.22 except the fused-indexer module-path alias (`items/code/`). Kernels: Triton / HIP generated with
  a kernel-generation tool by a kernel team; MD5-pinned per file in the source pack-up.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), DSA sparse attention (index top-k 2048, index page 64), MoE (257-expert weight
  tensor, top-k 9, hidden 6144), EAGLE MTP: K5 = 5/1/6 (ppda, llr5-llr37 before K3), K3 = 3/1/4 (llr27 onward, incl. llr42).

## Decode configurations
- ppda2: TP4 / DP4 DP-attention, `--mem-fraction-static 0.95`, max running 96, CUDA graph max bs 64, EAGLE 5/1/6.
- llr5-llr7: TP4 / DP4 DP-attention, EAGLE 5/1/6, teammate kit defaults (custom all-reduce off in llr5, on from llr6;
  decode mem stays 0.92 with custom AR + overlay per the pack-up note); `index_share_for_mtp_iteration=true`.
- llr42: llr37 stack (K3, FP8 draft experts, decode mem 0.95, custom AR on, C104).
- DCP rounds: TP4 EP4 DP1, `--dcp-size 4`, split-indexer envs on.

## Prefill (unchanged by this lever)
- ppda / llr: PP4 x TP1, chunk 8192, HiCache; same-node rounds: TP4 / DP4 DP-attention.

## Workload and measurement
- AgentX closed-loop agentic mix, 3600 s, 10 warm-up per lane; score = total tok/s per GPU over 8 GPUs.
- Simulated acceptance `SGLANG_SIMULATE_ACC_LEN` 3.61 (K5) / 2.99 (K3): speed only, no correctness.
- Decode step / running / prealloc statistics from the scheduler log lines over the steady window (a log-parsing
  script, `bneck`-style), per DP rank.
