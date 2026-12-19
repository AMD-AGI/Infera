# Environment (placeholder form)

## Hardware
- 2 nodes, each 8 x AMD Instinct MI355X (288 GB HBM per GPU); each leg used 4 GPUs.
- `<prefill-node>`: one prefill instance, TP1 x PP4 (one GPU per pipeline stage).
- `<decode-node>`: one decode instance, TP4 (ppdc rounds: DCP4, TP4 EP4 DP1 + `--dcp-size 4`; llr series: TP4 / DP4
  DP-attention).
- KV transfer: Mooncake RDMA, cross-node `<prefill-node> -> <decode-node>`. ppdc rounds: GPU0-3 and 4 RDMA NICs
  (decode registers all four rails, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`). llr series: GPU4-7 and 8 RDMA NICs on both
  legs (`MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`, `MC_MAX_MR_SIZE=1073741824`).
- Teammate comparison runs (second-hand): another node pair of the same type, 4 prefill + 8 decode GPUs (4+8) and
  2 prefill + 1 decode instances (2P1D).

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches, the same on both legs.
  - ppdc rounds: sglang overlay commit 93034eba91 (v0.5.22 dev) + the PP hidden-size fix (sglang commit ab7a898b77,
    `items/code/pp-hidden-size.patch`) + DCP transfer patches (not part of this lever).
  - llr series: sglang 0.5.22.dev20261018+g8dee3f6bdb; code reads quoted from sglang e9b22a0818; the teammate kit
    mounts a patched `deepseek_v2.py` (same 2-hunk fix) into the prefill container only.
- Mooncake transfer engine, aiter kernels (gfx950), RCCL.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): MoE (256 routed experts), DSA sparse attention with an indexer, MLA latent
  KV, EAGLE MTP (NextN draft layer). KV cache fp8_e4m3; DSA prefill/decode backend triton.

## Prefill (PP4 x TP1, as used from ppdc1 on)
- `--tp-size 1 --pp-size 4 --ep-size 1 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`.
- `--chunked-prefill-size 8192 --max-prefill-tokens 8192 --mem-fraction-static 0.88 --max-running-requests 256`.
- `--schedule-policy shortest-prefill-first`.
- HiCache: `--enable-hierarchical-cache --hicache-size 250` (260 in the ppdc rounds) `--hicache-ratio 1.5
  --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first`;
  `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (kit).
- EAGLE flags identical to the decode: `--speculative-algorithm EAGLE --speculative-num-steps 5
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` (3/1/4 in the later C104 stack).
- No OffloaderV2 args. Later additions (separate levers): `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`
  with the chunk-wait patch.
- Resulting memory (ppdc1, mem 0.88): per-stage KV 124.45 / 121.81 / 121.81 / 108.97 GB (PP0..PP3) + 7.08 GB draft
  KV on PP3; one pool of 10,738,496 tokens; available GPU memory after load 66.99 / 58.25 / 58.28 / 52.01 GB;
  HiCache host pool 22,569,472 tokens (260 GB per stage, 247 GB on the stage with packed MTP KV layers).
- Weights per stage (teammate): 93.5 / 104.8 / 104.8 / 98.1 GB + 21.6 GB draft layer on the last stage.

## Router
- KV-aware router; DP-rank affinity OFF with a PP prefill (`PD_DP_RANK_AFFINITY=0` in the harness,
  `INFERA_PD_DP_RANK_AFFINITY=false` router env). Decode-demand rank choice (R2) on in the llr series.

## Workload and measurement
- AgentX closed-loop agentic mix, 3600 s scored window, warm-up per lane; mean ISL ~110-130k tokens.
- Score = total tok/s per GPU over all GPUs of both legs (8 for 4+4). The harness must report prefill TP as tp*pp.
- Perf runs used simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61` at EAGLE 5/1/6; 2.99 at 3/1/4): no correctness
  claim. Correctness checks (teammate) used real acceptance: smoke incl. a 66k cold prompt, GSM8K 1319 at
  concurrency 64.
- Upstream reference: the 20/20/20/18 partition and chunk 8192 follow a GB300 Dynamo+SGLang recipe (as cited in the
  teammate kit).
