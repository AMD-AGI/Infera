# Environment — Phase 2 (v0.5.21 same-node P4D4), 2026-10-09 .. 10-19

Placeholders: `<tuning-node>` = the single 8-GPU node that hosts both legs (the phase used many such nodes, labelled
node-A ... node-L in the README; each run's node is listed there). `${MODEL_DIR}`, `${IMAGE}`, `${WORK}`,
`${HICACHE_DIR}` as in the knowledge base.

## Hardware (first-hand capture on node-A; other nodes were the same SKU)

| Item | Value |
|---|---|
| GPUs | 8 x AMD Instinct MI355X (gfx950), 288 GiB HBM each; KFD 24 compute HQDs per GPU, HWS scheduling, CWSR on |
| Roles | prefill = GPUs 0-3 (NUMA node 0), decode = GPUs 4-7 (NUMA node 1); router + etcd on the same host |
| GPU driver | amdgpu DKMS 6.14.14 |
| CPU / RAM | 2 x AMD EPYC 9575F 64-core (SMT2), 2.7 TiB RAM |
| OS / kernel | Ubuntu 24.04.4 LTS, 6.8.0-107-generic |
| KV path | Mooncake over HIP IPC / XGMI on the same host. RDMA NICs present but unused: `MC_TE_FILTERS=<non-existent device>` -> `Found 0 HCAs`, HIP transport x4 per leg |
| Container policy of the cluster | `--pid=host` denied (hence the decode PID offset); `--ipc host`, `--network host` allowed |

## Software

| Item | Value |
|---|---|
| `${IMAGE}` | SGLang v0.5.21-based ROCm image + local patches (base `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008`) |
| SGLang | `0.5.21.dev20261008+g11b1fb21de` (upstream commit `11b1fb21de1c48acee33c6f23a6fc57b1c322341`) + recipe patches + 3 runtime mounts (non-blocking kv-events publisher, absorb-bmm config off, Mooncake conn registration-base logging) |
| torch / ROCm | 2.9.1+rocm7.2.0, ROCm 7.2.0 (HIP 7.2.26015); triton 3.7.0 |
| aiter | `amd-aiter 0.1.23.dev183+ge7d2453f2` |
| Mooncake | faae8dd4 + port of Mooncake PR #4340 (HIP IPC interior-registration fix) |
| etcd | `quay.io/coreos/etcd:v3.5.14` |
| Router | Infera Rust router, policy kv-aware, prefill overlap weight 20.0, decode overlap weight 2.0, `INFERA_PD_DP_RANK_AFFINITY=true` |
| Bench client | AgentX via InferenceX `https://github.com/SemiAnalysisAI/InferenceX.git` @ `918524ff94045b3f091115f1051c22a8588edf2b`; dataset `semianalysisai/cc-traces-weka-062126`; full mode 3600 s, warm-up 10 per lane |
| Model | GLM-5.2-MXFP4 (`${MODEL_DIR}`), served name `glm5.2-mxfp4` |
| OffloaderV2 rounds | same image + `is_shuffled` patch (re-materialized expert weights keep the kernel-dispatch attribute; see `offload-is-shuffled`) |

Note: one node in the phase (node-F) ran its own build of the image (different build id); its rows carry that confound.

## Key server args of the reference recipes (first-hand from rendered launch commands / server_args)

| Arg | Prefill | Decode |
|---|---|---|
| parallelism | `--tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1` | same |
| DSA backends | `--dsa-prefill-backend triton --dsa-decode-backend triton` | same |
| KV | `--kv-cache-dtype fp8_e4m3`, page size 64 | same |
| mem fraction | 0.85 (e2g), 0.88 (q1), 0.90 (pf90 / ofg4b) | 0.95 (2,762,176 KV tokens/rank) |
| chunked prefill | 32768 | (32768 rendered, unused) |
| max running | 64 | 64 (e2g), 96 (q1 onwards) |
| graphs | `--cuda-graph-max-bs-prefill 64` | `--cuda-graph-max-bs-decode 64` |
| HiCache | `--enable-hierarchical-cache --hicache-size 450 --hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first` (ratio 1.5 also rendered; size wins) | none |
| spec | - (prefill did not carry EAGLE flags in this phase) | `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` |
| collectives | `--enable-aiter-allreduce-fusion` | `--enable-aiter-allreduce-fusion --disable-custom-all-reduce` |
| model override | `{"index_share_for_mtp_iteration":false}` | same |
| PD | `--disaggregation-mode prefill --disaggregation-transfer-backend mooncake` | `--disaggregation-mode decode ...` |
| offload (ofg4b) | `--offload-group-size 4 --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` | - |
| decode frontend (from 10-15) | - | `--tokenizer-worker-num 4 --detokenizer-worker-num 4` |

Key env (both legs unless noted): `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (prefill), `SGLANG_USE_AITER=1`,
`SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_DP_USE_GATHERV=1`, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800`,
`SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800`, `MC_TE_FILTERS=<non-existent device>`, `HSA_NO_SCRATCH_RECLAIM=0`
(prefill) / `1` (decode), decode `SGLANG_SIMULATE_ACC_LEN=3.61`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`,
`SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`. Container: `--network host --ipc host --shm-size 32g
--cap-add IPC_LOCK --ulimit memlock=-1:-1 --init`, decode command wrapped by a 30000-fork PID-offset loop.
