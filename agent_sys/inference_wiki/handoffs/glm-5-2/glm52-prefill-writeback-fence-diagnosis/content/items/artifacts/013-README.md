88: The trace is on node-024 at `$W/2p1d/exp/traces/prefill-185742-p0/`; output of `scripts/prof_breakdown.py`:
89: 
90: | | PP0 | PP1 | PP2 | PP3 |
91: |---|---|---|---|---|
92: | GPU busy (30 steps, converted per step) | 11.37 s (≈379 ms) | 11.80 s (≈393 ms) | 11.59 s (≈386 ms) | 9.23 s (≈308 ms) |
93: | DSA sparse MLA attention (triton `_sparse_mla_fwd_split_dim_kernel`) | 18% | 21% | 22% | 25% |
94: | DSA indexer (`_gluon_fp8_mqa_logits` + `topk_packed`) | 5% | 10% | 9% | 7% |
95: | GEMM (BF16 hipBLASLt `Cijk_*MT256x256`, MXFP4 `gemm2_a4w4`, a16w16, batched a8w8) | 14% | 18% | 19% | 21% |
96: | MoE (`mfma_moe1_*afp4_wfp4`) | 4% | 5% | 6% | 8% |
97: | NCCL (inter-stage send/recv) | 17% | 27% | 26% | 13% |
98: | Copy / other (HtoD, direct copy, Fill, etc.) | 32% | 19% | 14% | 24% |
99: (Share of kernel time; kernel time includes parallel streams, so it exceeds the busy time.)
100: 
101: - **The largest single item is the triton kernel of DSA sparse attention** (about 100 ms per stage per step); DSA in total takes about 30%–40% of compute; MoE only about 5%. Under load, prefill is slow in the long-context
