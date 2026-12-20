88: trace 在 138 `$W/2p1d/exp/traces/prefill-185742-p0/`，`scripts/prof_breakdown.py` 的输出：
89: 
90: | | PP0 | PP1 | PP2 | PP3 |
91: |---|---|---|---|---|
92: | GPU 忙碌（30 步，折每步） | 11.37 s（≈379 ms） | 11.80 s（≈393 ms） | 11.59 s（≈386 ms） | 9.23 s（≈308 ms） |
93: | DSA 稀疏 MLA attention（triton `_sparse_mla_fwd_split_dim_kernel`） | 18% | 21% | 22% | 25% |
94: | DSA indexer（`_gluon_fp8_mqa_logits` + `topk_packed`） | 5% | 10% | 9% | 7% |
95: | GEMM（BF16 hipBLASLt `Cijk_*MT256x256`、MXFP4 `gemm2_a4w4`、a16w16、batched a8w8） | 14% | 18% | 19% | 21% |
96: | MoE（`mfma_moe1_*afp4_wfp4`） | 4% | 5% | 6% | 8% |
97: | NCCL（级间收发） | 17% | 27% | 26% | 13% |
98: | 拷贝 / 其他（HtoD、direct copy、Fill 等） | 32% | 19% | 14% | 24% |
99: （占 kernel 时间的比例；kernel 时间含并行流，所以大于忙碌时间。）
100: 
101: - **最大的单项是 DSA 稀疏 attention 的 triton kernel**（每级每步约 100 ms），DSA 合计约占计算的 30%–40%；MoE 只有约 5%。负载下 prefill 慢在长上下文的
