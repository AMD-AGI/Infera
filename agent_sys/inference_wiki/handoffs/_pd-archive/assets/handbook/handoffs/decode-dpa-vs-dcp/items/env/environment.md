# Environment (placeholder form) — decode layout DPA4 vs DCP4, GLM-5.2, 2026-10-21..23

## Hardware
| Campaign | Nodes | Decode GPUs | KV transport |
|---|---|---|---|
| cross-node (dcpx*, dpax1, ppdc*, ppda1) | `<prefill-node>` GPUs 0-3 -> `<decode-node>` GPUs 0-3, 8 x AMD Instinct MI355X (gfx950) per node, amdgpu 6.14.14 | 4 | Mooncake RDMA, 4 rails (one NIC per GPU, rails isolated: NIC i reaches only NIC i); decode registers all 4 NICs; `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`, `MC_MAX_MR_SIZE=1073741824`, `MC_GID_INDEX=1` |
| same-node r-series (pdBeperf-r2/r4/r5b) | `<node-A>` (6.14.14, SDMA on) and a 6.16 node (`HSA_ENABLE_SDMA=0`) | GPUs 4-7 | Mooncake over XGMI (HIP IPC); RDMA filtered out |
| teammate kit S1/S2/S2n (same-node) | one MI355X node per stage, different nodes per stage | GPUs 4-7 | Mooncake HIP IPC |
| mixed (non-PD) DCP4 and decodebench | `<bench-node>`, two 4-GPU servers (GPUs 0-3 / 4-7), `HSA_ENABLE_SDMA=0` | 4 per server | — |

## Software
| Component | Version |
|---|---|
| `${IMAGE}` | SGLang v0.5.22-based ROCm image (upstream `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020`) + Mooncake `faae8dd4` with Mooncake PR #4340 ported (+ dest-local-rail, ib-timeout, dest-pinned-HCA patches for the cross-node fan-out) + local patches |
| SGLang source | mounted read-only over the image on both legs: main `fda84f80b7` + PR #44322 + local DCP-PD commits, head `93034eba91` (r4: `ae529c96bf`); decode server-info `0.5.22.dev20261020` |
| aiter / triton / torch / ROCm | 0.1.25.dev178 / 3.7.0 / 2.9.1+rocm7.2.0 / 7.2.0 |
| Older DPA4 references | g3x1 (cross-node, 25,524) and e2g (same-node, 22,114) ran a SGLang v0.5.21-based image |
| Prefill-side transfer patches (DCP runs, mounted on the prefill) | Mooncake transfer-queue shard by a hash of the bootstrap room, DCP pack with cached device metadata + priority stream, no default-stream wait (local patch env switches); see `dcp-pack-fix` |
| Decode memory patch (DCP mem > 0.85) | all-rank `torch.cuda.empty_cache()` when device free < 6 GiB (see `allocator-empty-cache`) |
| Router | Infera rust router, kv-aware; DP-rank affinity on for DPA4, `INFERA_PD_DP_RANK_AFFINITY=false` for DCP4 |
| Client | AgentX closed loop (InferenceX `918524ff`, aiperf 0.12.0 in the r-series), 3600 s (teammate kit 1800 s), 10 warm-up requests per lane |

## Model
`${MODEL_DIR}` = GLM-5.2-MXFP4: 78 MLA layers (latent 512 + rope 64, fp8_e4m3 = 576 B per layer per token), DSA
indexer (21 full layers x 132 B index-K per token, index_topk 2048), 1 NextN draft layer used as EAGLE 5/1/6;
q_b_proj / kv_b_proj / o_proj BF16 in the checkpoint.

## Prefill legs used
- DCP r-series and dcpx/dpax1: prefill TP4 / DP4 with DP attention (cross-node: OffloaderV2 G3K1, HiCache 260 GB/rank,
  mem 0.90, chunk 32768, prefill MTP on in dpax1 and dcpx11).
- ppdc*/ppda1 and the teammate kit: prefill PP4 x TP1.

## Secrets / access
Cluster login, docker on the nodes, model access. No values recorded here.
