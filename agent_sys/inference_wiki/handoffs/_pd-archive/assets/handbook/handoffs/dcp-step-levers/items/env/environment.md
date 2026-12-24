# Environment (placeholder form) — DCP decode step levers, GLM-5.2, 2026-10-21/22

## Hardware
- Decodebench (T7-T16) and the all-gather microbench: one `<bench-node>`, 8 x AMD Instinct MI355X (gfx950), amdgpu
  6.16.13; two 4-GPU servers (GPUs 0-3 and 4-7), each pinned to its NUMA CPU set (`--cpuset-cpus`,
  `SGLANG_SET_CPU_AFFINITY=0`) with a PID offset between the two containers (ROCm IPC failed when an exporter pid
  equalled an importer pid); `HSA_ENABLE_SDMA=0` on every container (weight load hung otherwise on 6.16 nodes).
- Custom-AR decodebench and the mixed AgentX runs: another 8 x MI355X `<bench-node>` (6.16, SDMA=0).
- T18 (combined ON/OFF, EP4/EP1): an 8 x MI355X node with amdgpu 6.14.14, no SDMA override, halves not swapped.
- PD rounds (pdBeperf-r2/r4): same-node 1P1D P4D4 on `<node-A>` (6.14.14), prefill GPUs 0-3, decode GPUs 4-7, Mooncake
  over XGMI via HIP IPC. pdBeperf-r5b on a 6.16 node (SDMA=0). Custom-AR memory probe on a separate MI355X node.

## Software
| Component | Version |
|---|---|
| `${IMAGE}` | upstream `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020` (decodebench); PD legs: the same + Mooncake rebuilt with Mooncake PR #4340 |
| sglang in image | 0.5.22.dev20261020 |
| sglang source used | mounted read-only over the image's `python/sglang`: main `fda84f80b7` + PR #44322 (merge `4792dc0e52`) + local DCP-PD commits; per test: T7 `6ee35f3617` (contains `a04c3f8e0c`), T9 `6ffb90ae6b`, T10/T11 `636cc68dd0`, T12 `da6e383513` (contains `0347a6d47e`), T15/T16/T18 and r5b `93034eba91`; PD r2/r4 `ae529c96bf` |
| aiter | 0.1.25.dev178 |
| triton | 3.7.0 (amd, ROCm 7.2.0) |
| torch | 2.9.1+rocm7.2.0 |
| ROCm | 7.2.0 |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4: 64 heads, 78 target MLA layers, q_lora_rank 2048, kv_lora_rank 512, qk_nope 192, rope 64, v_head 256, index_topk 2048, 21 full + 57 shared indexer layers, 1 NextN draft layer; `q_b_proj`/`kv_b_proj` BF16 in the checkpoint; checkpoint config sets `index_share_for_mtp_iteration: true` |
| ATOM comparison (second-hand) | ATOM `661ef766` + aiter `9205e1059`, image `rocm/atom-dev:nightly_202610131505`, Infera PR #209 |

## Decodebench server (per arm)
```
--tp 4 --ep 4 --dcp-size 4 --kv-cache-dtype fp8_e4m3
--dsa-prefill-backend triton --dsa-decode-backend triton
--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6
--chunked-prefill-size 32768 --mem-fraction-static 0.85 --max-running-requests 80 --cuda-graph-max-bs-decode 64
env: SGLANG_USE_AITER=1 SGLANG_OPT_USE_TOPK_V2=true
     SGLANG_SIMULATE_ACC_LEN=3.61 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
     (sim vars omitted for correctness gates)
arm env: one of SGLANG_DSA_DCP_KEEP_KV_B_BF16=1 / SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 / SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1,
         or the extra arg --disable-custom-all-reduce
```
- One aiter JIT cache directory per container / GPU slot (two servers sharing one dir left a 0-byte custom-AR module).
- Workload contexts: 34K (`30000` words prompt, 2000 output, N 8/16/24/32), 150K (`132000`, 1500, N 8/16/24),
  ~200K (`175000`, 1200, N 16/24/32), ~180K (`157500`, 1200, N 16/24/32).

## PD decode leg (DCP4) as scored
TP4 / EP4, DP1 (no DP attention), `--dcp-size 4`, EAGLE 5/1/6, CUDA graph max bs 64, max running 64, mem 0.85,
fp8_e4m3 KV, triton DSA backends, custom AR on + `--enable-aiter-allreduce-fusion` (r4 onward), index_share false,
router PD DP-rank affinity off. r5b adds `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1`, `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1`,
`SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`, ROCm debug agent off. Benchmark: InferenceX AgentX replay (aiperf 0.12.0), C40,
3600 s window, A1 on a fresh stack then `/flush_cache` and scored A2; score = total tok/s / 8 GPUs.
