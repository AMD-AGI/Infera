# P4: vLLM's gfx950 fp8 sparse-MLA prefill kernel in SGLang (DSv4.1-Flash, MI355X) - 2026-11-30

Result [FH, one run each, <recorded-node> GPUs 0,1]: tool2 prefill ISL 16,384/rank (EP1 nofuse a4w4, TP2 DPA2), P3 -> P4:
TTFT 371.5 -> 350.1 ms (-21.4 ms, -5.8%); `attn.<rest>` 65.35 -> 41.73 ms (-23.6 ms). Prefill sparse-attention kernel
time per forward 46.8 ms (18 x 2,501 + 2 x 899 us) -> 23.4 ms (20 x 1,172 us); vLLM reference 21.1 ms (20 x 1,057 us).
Op error vs an fp32 reference is at parity with P3 (both fp8: rel-Frobenius ~4.2%; OPUS bf16 0.19%).

## 1. vLLM call chain [FH, code read: vLLM source 7a62ca066 at dsv41_vllm_pd_20261119/source/vllm, aiter in the image]
