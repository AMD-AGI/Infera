| op | schema | workloads | measured | min | max | >=1.05 |
|---|---|---|---|---|---|---|
| deepseek_v4_hc_boundary_norm | deepseek_v4_hc_boundary_norm_mxfp8_hc_mult4_hidden_size5120_n_mix24 | 21 | 21 | 1.808 | 2.206 | 21 |
| dsv4_low_ratio_indexer | dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512 | 21 | 21 | 1.674 | 8.804 | 21 |
| dsv4_low_ratio_indexer | dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048 | 21 | 21 | 3.62 | 6.791 | 21 |
| dsv4_low_ratio_indexer | dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048 | 21 | 21 | 1.225 | 1.482 | 21 |
| fused_moe | fused_moe_interleave_has_expert_mask_has_swiglu_limit_gate_up_interleaved_model_dim5120_n_experts96_topk6_inter_dim2304_global_experts384 | 21 | 21 | 0.968 | 1.133 | 2 |
| mxfp8_linear | mxfp8_linear_n4608_k5120 | 26 | 26 | 1.008 | 1.254 | 25 |
| mxfp8_linear | mxfp8_linear_n32768_k1280 | 32 | 32 | 1.028 | 1.327 | 31 |
| mxfp8_linear | mxfp8_linear_n1792_k5120 | 16 | 16 | 0.905 | 1.332 | 12 |
| mxfp8_linear | mxfp8_linear_n5120_k2304 | 38 | 38 | 1.185 | 1.752 | 38 |
| mxfp8_linear | mxfp8_linear_n5120_k8192 | 6 | 6 | 1.133 | 1.195 | 6 |
| sparse_mla | dsv4_sparse_decode_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 | 21 | 21 | 1.214 | 1.637 | 21 |
| sparse_mla | dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size256_n_extra_indices512 | 21 | 21 | 1.05 | 1.601 | 21 |
| sparse_mla | dsv4_sparse_decode_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size256_n_extra_indices512 | 21 | 21 | 1.222 | 1.625 | 21 |
| sparse_mla | dsv4_sparse_decode_inv_rope_pos_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size128_n_extra_indices512 | 21 | 21 | 1.045 | 1.606 | 20 |
