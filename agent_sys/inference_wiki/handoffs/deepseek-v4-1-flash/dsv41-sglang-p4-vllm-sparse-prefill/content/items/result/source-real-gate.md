
## 2026-11-30 07:20-08:20Z (leader)
- P4 (vendored vLLM aiter 0.1.29 Gluon _sparse_mla_fp8, overlays/p4_vllm_smla md5 9d5ba336): in-process TTFT 371.5 -> 350.1 ms; sparse
  kernel 46.8 -> 23.4 ms/fwd (vLLM 21.1); GSM8K-200 on real inputs 0.90 (p4acc on <recorded-node>), no fallback. research/q20261130/attn/.
- P5 (overlays/p5_vllm_smla_fused: inverse RoPE + MXFP8 quant in the sparse-kernel epilogue, env SGLANG_DSV4_P5_FUSED=1): TTFT 345.0 ms;
