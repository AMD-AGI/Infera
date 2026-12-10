# Full-scale two-node stage (12-10, crusoe), decode variant "AMD recipe decode":
#   node A: four independent prefill instances, each DP2 with k50's prefill as it runs on the 8a13616 image (= the prefill
#           of arms/x01-p2-d8dep8mega.sh: k60's prefill + --long-prefill-token-threshold 8192), on GPUs 0,1 / 2,3 / 4,5 / 6,7;
#   node B: one 8-GPU decode instance = AMD's DEP8 decode recipe (TP1 x DP8 + EP8, MegaMoE experts + MoRI dispatch/combine +
#           the fused_ep8 single-kernel MoE route + S49 static expert placement + every amd_kernels route), sized for full load.
#   Run with scripts/pipeline_xnf.sh (queue entry: QL_PIPELINE=pipeline_xnf.sh); plan: opt/.../analysis/
#   p4d4-pipeline-plan.zh-CN.md section 10.
# Decode = arms/x01-p2-d8dep8mega.sh (read it for the recipe and the k50 decode patches it drops) with its scheduling shell
# resized from AMD's 72 requests per rank to the full-scale load:
#   load       c4608-5120 over 8 decode ranks = 576-640 sessions per rank, ~350-450 running per rank (k50 P2D2 at c1152,
#              2 decode ranks: running p50 408 per rank, KV usage p50 0.89 / p90 0.97, cr-Q-020-k50 compare.txt).
#   max-num-seqs 512 per rank (XF_D_MNS; AMD 72).
#   MNBT 2048 (XF_D_MNBT): a full step is 512 x (1 + k) = 1,536 rows at k = 2 plus newly admitted requests; below 1,536 the
#              scheduler would leave running requests out of a step. MNBT is also the per-rank token capacity of MoRI and of
#              MegaMoE (vLLM sizes both from max_num_batched_tokens; MegaMoE rounds to the next power of two: 2048).
#   CUDA graphs: arms/_full_d8_graphs.inc (3, 6, ..., 96, then every 24 rows to 1,536; FULL_DECODE_ONLY).
#   MoRI symmetric heap 32G (XF_MORI_HEAP; AMD 16G at a capacity of 1,024 tokens per rank): MegaMoE keeps its dispatch /
#              combine workspaces on the heap and they grow with the capacity (2,048 here).
#   GMU 0.86 (XF_D_GMU; AMD 0.88): vLLM requires free HBM at start >= GMU x 288 GiB, and the heap is taken first. k60 measured
#              267.8 GiB free with a 16G heap (0.93 failed), so a 32G heap leaves ~252 GiB -> GMU <= 0.874. EP8 holds 1/8 of
#              the experts per GPU instead of k50's 1/2, so KV per rank is still larger than k50's at GMU 0.945.
#   amd_kernels row ranges (vllm/models/deepseek_v41/amd/akr_config.py GATES; rows per rank = running requests x 3):
#      up to 1,024 rows (<= 341 requests): rope_insert, norm_dual, compressor, kv_score, wo_a, router, mhc_tail, draft_router,
#        fused_ep8 (decided on the DP-group MAXIMUM: one rank above 1,024 rows sends all 8 to the unfused MegaMoE path);
#        main_proj 640-1,024; wq_b and wo_b 769-1,024 (FlyDSL / AITER below);
#      up to 768 rows (<= 256 requests): dense_gemm, indexer, sparse_mla; shared_expert and mhc_ffn <= 192 rows (64 req.),
#        markov <= 160, mhc_wo_b <= 64; mhc_seam 1-288 and 513-720 rows; lm_head 113-128 and 496-512 rows;
#      above 1,024 rows (more than 341 running requests per rank, i.e. most of a full-load window) EVERY route runs the stock
#        kernel. AMD's recipe (72 requests x 6 rows = 432) never leaves the ranges. The d-step-bins analysis (step time by
#        running requests per rank) shows the step-time jump at 256 / 341 requests directly.
#   AgentX metadata: DECODE_EP=8 (AGENTX_DECODE_EP; the GPU count is unchanged: 4 x 2 + 8 = 16).
# Knobs: XF_D_MNS XF_D_MNBT XF_MORI_HEAP XF_D_GMU XF_GRAPH_FINE_MAX XF_GRAPH_STEP, and x01's X_S49 / X_DISABLED_ROUTES /
#   X_TRANSIENT_GIB. GATE=1 is forced by k38 (numerics change).
X_D_MNS=${XF_D_MNS:-512} X_D_MNBT=${XF_D_MNBT:-2048} X_MORI_HEAP=${XF_MORI_HEAP:-32G} X_D_GMU=${XF_D_GMU:-0.86} X_D_GRAPH_LIST=0
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/x01-p2-d8dep8mega.sh
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/_full_d8_graphs.inc
export AGENTX_DECODE_EP=8
