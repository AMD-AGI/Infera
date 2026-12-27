# Environment (placeholder form)

## Hardware
- 2 nodes x 8 AMD Instinct MI355X (gfx950, 288 GB HBM per GPU), AMD EPYC host CPUs, Ubuntu 24.04.
- PD runs used 4 GPUs per leg: `<prefill-node>` (prefill) -> `<decode-node>` (decode), cross-node.
- KV transfer: Mooncake over RoCE RDMA (ionic NICs; rails physically isolated, rail i reaches only rail i),
  `MC_GID_INDEX=1`, per-GPU NIC pinning.
- Aggregated (teammate) tests: one node, 4 GPUs, TP4 + DP4 attention.

## Software
- September bisect (R03-R07, t2e/t2f): `${IMAGE}` = SGLang `0.5.19.dev20260917+ga9fb1c3238`, base
  `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917` + a DSA patch set; "nextnfix" variant adds the GLM NextN
  shared-experts-fusion class attribute. Host ROCm driver 6.14.14.
- October runs: `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (llr runs, teammate PD and aggregated
  tests); some aggregated tests on a v0.5.21-based image.
- aiter custom all-reduce (`AiterCustomAllreduce`), QuickReduce with `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` inherited
  from the base image.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), DSA attention (triton prefill/decode backends), KV fp8.

## September PD shape (R03-R07)
- Prefill: TP4 / DP4 DP attention, 4 GPUs; decode: TP4 / DP4 DP attention, 4 GPUs.
- Decode: EAGLE 5 steps / topk 1 / 6 draft tokens, `--mem-fraction-static 0.85`, HiCache off,
  `--json-model-override-args {"index_share_for_mtp_iteration":false}`, `--enable-aiter-allreduce-fusion` (emitted
  unconditionally by the launcher; made conditional via `AITER_ALLREDUCE_FUSION`), `PD_DP_RANK_AFFINITY=1`.
- Real acceptance: `SGLANG_SIMULATE_ACC_LEN` unset (kit: `DECODE_SIMULATE_ACC_LEN=""`).
- Workload: 16 sequential identical temperature-0 requests + probe script (ladder max_tokens 1/3/8, 8-way load).

## t2e / t2f cost A/B
- Same v0.5.19 stack, cross-node 1P1D TP4/DP4 DPA, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61` (timing only),
  HiCache on (base image, stock kernels), mem 0.85, chunk 32768, IndexShare off, AgentX 3600 s at C40 and C56, total tok/s.

## llr5 / llr6 (October, PD 4+4)
- Prefill PP4 x TP1 (`<prefill-node>` GPU4-7), decode TP4 / DP4 DPA (`<decode-node>` GPU4-7) with a custom decode
  kernel overlay, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`, AgentX C80 3600 s, score = tok/s per GPU over 8 GPUs.
- Toggle: launcher hook `DECODE_CUSTOM_AR=1` strips `--disable-custom-all-reduce` from the decode args.
