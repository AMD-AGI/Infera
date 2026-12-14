# Environment (placeholder form)

## Our runs (llr11 reference, llr12 lever), 2026-10-24
- Hardware: two 8-GPU MI355X nodes. Prefill on GPU4-7 of `<prefill-node>`, decode on GPU4-7 of `<decode-node>`.
  - The two legs are cross-node.
  - 8 RDMA rails per node; all 8 are registered on both legs.
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; SGLang commit `e9b22a0818`).
  - Mooncake transfer backend.
  - Infera router (kv-aware policy, prefill overlap weight 20, decode overlap weight 2, `decode_input_demand: On`,
    session TTL 3600 s). The router commit inside the image is unknown.
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}` (MoE, MLA + DSA sparse indexer, EAGLE MTP).
- Prefill: PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1`, `index_share_for_mtp_iteration=true`, prefill radix +
  HiCache (hit about 0.964).
- Decode:
  - TP4/DP4 DP attention, EAGLE 5/1/6, page size 64, mem fraction 0.93;
  - custom all-reduce on, `SGLANG_OPT_USE_TOPK_V2=false`;
  - the kernel team's decode overlay (sparse/indexer/MoE kernels) mounted read-only.
- Workload: AgentX C80, 3600 s, warm-up 10 requests per lane. Simulated acceptance `SGLANG_SIMULATE_ACC_LEN=3.61`, so
  there is no correctness claim.
- Score: total tok/s per GPU over 8 GPUs.

## Teammate runs (second-hand)
- 2026-09-24: P4D4, TP4/DP4 DPA both legs, GPU2-5 of `<node-A>` (prefill) and `<node-B>` (decode).
  - `${IMAGE}` = SGLang v0.5.19 base `a9fb1c3238` + Infera + patch 01 (opt-in env) + MTP NextN fix + HiCache patches.
  - Prefill HiCache write_through, ratio 1.5. `PD_DP_RANK_AFFINITY=1`. FP8 KV, page 64.
  - C40 perf runs used sim acceptance 3.61. The GSM8K gate used real acceptance.
- 2026-09-28: P8D8 on `<cluster>`, C80, sim acceptance 3.61, same v0.5.19-era stack.
- 2026-10-10: P8D4 with R2 decode demand, decode radix on, decode FP8 KV.

## Upstream references
- sglang #19746: the original decode radix cache PR. It added the speculative-decoding rejection.
- sglang #40857: allows EAGLE/EAGLE3 and fixes SWA double ownership. Merged to main 2026-10-14 (it was open at the
  2026-09-28 snapshot; status re-checked 2026-10-29).
- sglang #40681: draft, closed. sglang #40263: DSPARK allowed. sglang #38292: L2-only decode radix.
- Infera #184: draft opt-in. Infera #188: R2 decode demand. Infera #209: ATOM kit. Infera #210: v0.5.22 port, where
  the opt-in patch is a no-op.
