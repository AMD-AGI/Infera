# Indexer round 2 steering (DSA logits FP4 row-group page8 + top-512 paged transform, gfx950)
Round 1 independent re-measure: 1.10x (bin S) / 1.16x (bin M). Goal >= 2x; every case >= 1.0x. Sources: research/round2_refs/indexer_refs.md + indexer_review.md.
Scope = logits + top-k only (layers 2/8/14 width L/2, layer 20 width L + block pick, 24-36 width 16384). No collectives this round.

## Where the time goes (measure/HOT_OPS.md:49-50,93)
- B40 L300k: 1.40 ms/step; e2e ctx ~250k: logits 0.68 + top-k 0.48 ms. Top-k is ~30-41% of the indexer.
- Top-k re-reads the [T, L/2] fp32 plane the logits kernel just wrote (its own histogram pass). T = 6B up to 240.

## Read first
1. AKLR FlyDSL top-512 paged, MIT. Baseline = sglang `topk_transform_paged_v2`, i.e. OUR incumbent; 1.847x (45.1 us)
   at n_tokens 256 x 262,208 cols (only measured point). git clone --filter=blob:none git@github.com:AMD-AGI/AKLR.git
   && cd AKLR && git checkout 7ce3f94 (local copy: research/aklr_clone):
   aklr/plugins/aiter/provider/topk/impls/flydsl/topk_transform_paged_page_size64_has_page_tables_topk512/bbad5819a71e690e.json
   (kernel in kernel.sources[0]; 2 launches: per (row,16K chunk) threshold keeping <= 1024, then radix select + page write).
2. aiter #8877 c73301020 (+ #5677 8f616e15e), MIT, NOT in our aiter 581579ab. Built for exactly our call mix
   (3x top-512 over L/2, top-2048 block pick, 5x top-512 over 16384, 6 rows/seq). Per call 4-30% faster than aiter's
   previous decode top-k (MI355X, FlyDSL 0.5.3, N(0,1) fp32); vs our topk_v2 unknown [ND]; ATOM e2e +0.21%.
   git clone --filter=blob:none --sparse https://github.com/ROCm/aiter && cd aiter && git checkout 826369e9a &&
   git sparse-checkout set aiter/ops/flydsl/kernels/topk aiter/ops/opus csrc/kernels/opus_mqa_logits/mqa_topk_bf16
   -> aiter/ops/flydsl/kernels/topk/{radix_topk_one_block,topk_per_row_decode,topk_per_row_decode_adaptive}.py,
      aiter/ops/topk_decode_gate.py (shape-picked dispatch). Check our FlyDSL version first [ND].
3. sglang gfx950 fused DSA indexer (#38583 964fd6af9, Apache-2.0; topk derived from aiter coop_topk, MIT). Already in
   our tree: research/sgl5d5/python/sglang/kernels/jit/csrc/dsa_gfx950/{paged_mqa_logits.cuh,topk_transform.cuh},
   wrapper srt/layers/attention/dsa/gfx950_fused_indexer.py:22-33. Measured (#43643, GLM-5.3, FP8 keys, layer-0
   Indexer.forward_cuda, graph): 200k ctx 6/24/48 rows -35/-40/-42%; 64k -30..-32%; 4k x 48 rows +17..+25% (SLOWER).
4. aiter #8560 fe89a5354 (same clone, csrc/kernels/opus_mqa_logits/mqa_topk_bf16/, aiter/ops/opus/mqa_topk_bf16.py):
   fused bf16 logits + top-2048, never writes the score plane; 1.31x at 17,408 x 69,632 (prefill shape).

## Port to our shapes
- Logits epilogue emits a fine histogram + coarse summary (ref 3) or a sampled threshold tau (ref 4) per row, so top-k
  needs no histogram pass over the fp32 plane; top-k splits a row over many blocks that agree on the threshold.
- Replace topk_v2 with ref 1's two-launch scheme; re-tune CHUNK/CAP for T = 6..240 and widths 16384 / L/2 / L.
- Shape-picked top-k variants per width class (ref 2's gate): one-block kernel for ~8K-20K planes (layers 24-36), CU-split
  for long L/2 rows.
- Layer 20: emit block maxima in the logits epilogue instead of the separate Triton block-score pass
  (candidate_blocks_hip.py:60; idea from aiter Gluon #5834).

## Do NOT copy
- Ref 3 / AKLR FP8 logits kernels: FP8 e4m3 + fp32 scale (132 B/key), page 64, 48-row cap, top-2048. Ours: FP4 68 B/key
  row-group page8 (fp4_indexer_hip.py:815-824), top-512, up to 240 rows. Port the fusion idea, not the load path.
- AKLR top-512 page size 64 vs our `indexer_metadata.compressed_page_size` (low_ratio_backend_hip.py:476; value [ND]):
  verify the page-slot transform before trusting outputs.
- aiter OPUS MXFP4 logits #6952: needs the 64-row FP4 layout; our pool is row-group page8. Not a drop-in route.
- `v_pk_fma_f32 op_sel:[0,1,0]`: intermittent wrong results on gfx950 with a concurrent GEMM (aiter #8190). Avoid.
- bf16 logits (sglang #40764, B200): exactness vs fp32 top-512 unverified; only with a measured selection-diff check.

## Targets [I: arithmetic from the numbers above]
- Top-k alone at ref-1 speed (1.85x) saves ~14-19% of the indexer: ~1.16-1.23x. Not enough alone.
- Top-k swap + logits/top-k fusion at ref-3's long-context level: bin S >= 1.5x, bin M >= 1.6x geomean; 2x needs
  the logits kernel itself faster too (report achieved HBM GB/s of key bytes per case).
- Short-L cases (L < 16384, unfiltered graph) are where ref 3 got slower: gate any fused path by width/rows.

## Non-regression rule
Every workset case (bins S and M, all L classes: 8192 / 131072 / 307200) >= 1.0x vs the incumbent; top-512 index set
must match the incumbent's selection under the sealed gate; no NaN; graph replay matches eager. Any case < 1.0x => not a keep.

## Added by the leader (user request 2026-12-03): DeepSelect (DeepSeek's own DSA TopK)
- deepseek-ai/DeepSelect @ e90f113014a2b8ad49082ecc4829c4511b1e9c13 (read-only clone on NFS:
  /shared_nfs/yihou/dsv41_decode_kf/refs/DeepSelect). TopK kernels for DSA and samplers, NVIDIA CUDA + Huawei Ascend only;
  2-20x vs torch.topk; optimized for topk=512 ("Lightning Indexer" case: bf16 input, any batch, any vocab, topk <= 4096).
- Read docs/DeepSelect-deep-dive.md (algorithm) and csrc/ (CUDA implementation). Port the SELECTION ALGORITHM ideas to
  HIP/gfx950 (wave64, LDS size, no warp-level CUDA intrinsics); do not copy CUDA code paths verbatim.
- Differences to respect: our top-k input is the fp32 logits plane [T, L/2] (or block scores), paged/page8 index
  transform, unordered output allowed (rows unordered in the incumbent), T = 6B <= 240, widths up to ~150k (L/2 at 300k)
  and 16384 on layers 24-36. Its README recommends sorted_index off and return_value off - matches our need (indices only).
