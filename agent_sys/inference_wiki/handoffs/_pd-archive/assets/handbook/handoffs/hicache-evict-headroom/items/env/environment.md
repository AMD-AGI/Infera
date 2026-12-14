# Environment (placeholder form)

## Hardware
- 2 nodes, each with 8x AMD MI355X (288 GB HBM class) and 8 ionic RDMA NICs.
- Prefill: GPUs 4-7 of `<prefill-node>`, one instance, TP1 x PP4. Host DRAM about 2.75 TB; this capped the
  host-tier size (500 GB/rank x 4 plus the indexer pool, pinned).
- Decode: GPUs 4-7 of `<decode-node>`, one instance, TP4 / DP-attention 4.
- KV transfer: Mooncake over RDMA, `MC_GID_INDEX=1`, all 8 ionic devices listed.

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image plus local patches. Same image on both legs.
- Prefill-only mounts (read-only bind mounts over files in the image):
  - `disaggregation/prefill.py` = the teammate's PP chunk-wait patch "v3" (in every run of this family);
  - `mem_cache/unified_radix_cache.py` = E1 evict-headroom patch (E1 runs only);
  - `managers/cache_controller.py` = E2 no-write-fence patch (prepared, never run).
- Decode mounts (unchanged across the family): kernel overlay (sparse MLA / indexer / MoE kernels), two tuned aiter
  BF16 GEMM CSVs, custom all-reduce on, `SGLANG_OPT_USE_TOPK_V2=false`.
- Router in PD mode with one prefill worker and one decode worker (dp_size 4).
- Benchmark: aiperf, scenario `inferencex-agentx-mvp`, public trace dataset, `--concurrency 104
  --benchmark-duration 3600 --warmup-requests-per-lane 10 --random-seed 42`, server metrics scraped from router,
  prefill and decode.

## Serving flags (prefill, from the site env; the HiCache flags are the kit defaults)
- `--pp-async-batch-depth 1`, PP chunk 8192, MTP `--speculative-num-steps 3 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4`, `--json-model-override-args {"index_share_for_mtp_iteration":true}`.
- Env `SGLANG_PP_COMM_OVERLAP=1`.
- HiCache: `--hicache-write-policy write_back`, `--hicache-size 250` GB per rank (kit default; 300 / 500 in
  variants).
- Simulated acceptance length 2.99 (harness `SIM_ACCEPT_LEN`), not real acceptance.

## Decode flags
- `--mem-fraction-static 0.95 --stream-interval 30`, the same MTP 3/1/4 and index_share override.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: MoE, MLA latent KV (576 B per token per layer), DSA sparse attention with an
  indexer (extra host pool, about +23 % on top of `--hicache-size`), MTP draft. No sliding-window attention.

## Upstream references
- SGLang v0.5.22 (unified radix cache, HiCache cache controller), Mooncake transfer engine, aiter (GEMM CSV
  tuning), InferenceX AgentX DRAM budget (InferenceX #4045 / #4308: 1,499 GB per 4-GPU MI355X server at
  dram-utilization 1.0).
