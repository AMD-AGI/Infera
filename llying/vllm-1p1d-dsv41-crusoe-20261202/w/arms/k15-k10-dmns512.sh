# k15 (12-03, crusoe) = k10 + decode --max-num-seqs 1024 (default) -> 512. The decode leg's largest non-weight buffer is the
# lane-0 indexer decode-logits workspace, reserved by the profiling run at rows x L x 4 B x 1.125 with
# rows = min(max_num_batched_tokens, max_num_seqs x (k+1)) = min(4096, 5120) = 4096 -> 18.0 GiB per rank
# (rocm_paged_mxfp4_indexer.py:260-290, rocm_aiter_mla_sparse.py:1324-1347; layer 20 is a ratio-1 candidate source, L=1M).
# S=512 -> rows 2560 -> 11.25 GiB (-6.75), plus DraftLogitsCache S x k x V fp32 (-0.99, probabilistic drafts), penalties
# (-0.25) and block tables: ~ -8 GiB non-KV -> decode KV 95.2 -> ~103 GiB (+8%). Running per rank peaked at 424 (A/130),
# c960 = 480 per rank max; graph cap 458 reqs < 512 stays. Check: "Available KV cache memory" ~103 GiB, "GPU KV cache size"
# ~67-68M tokens, "Actual usage is ~163 GiB for consumed"; steplog-d reqs never pinned at 512; no workspace-locked assert.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k10-k09-k08.sh
D_ARGS_X+=(--max-num-seqs 512)
