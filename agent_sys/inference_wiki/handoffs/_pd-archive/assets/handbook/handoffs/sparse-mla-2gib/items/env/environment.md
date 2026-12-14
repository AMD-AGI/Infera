# Environment (placeholder form)

## Hardware
- One AMD MI355X GPU (gfx950, 288 GB HBM class) on `<tuning-node>`, selected with `HIP_VISIBLE_DEVICES`.
  The benchmark needs room for the largest pool tested (90 GB) plus the query and output tensors.
- No network or second node involved.

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image plus local patches (the image the PP4 prefill ran with).
- Triton 3.7.0 as shipped in that image. The 2^31-byte buffer-load rule was read in Triton 3.7.0
  `triton/backends/amd/compiler.py` lines 189-216 (teammate code read).
- Kernel module: `sglang.kernels.ops.attention.dsa.triton_sparse_mla` of the image's SGLang overlay
  (`triton_sparse_mla_fwd`, `_sparse_mla_fwd_split_dim_kernel`, `_sparse_mla_fused_kernel`,
  `_triton_sparse_mla_fwd_splitk`). Module path may differ in other SGLang versions.
- PyTorch from the image (`torch.float8_e4m3fnuz` or `torch.float8_e4m3fn`, chosen by the kernel module).

## Benchmark
- `items/code/bench_sparse_mla.py` (teammate script) mounted into the container at `/w`, run with
  `--entrypoint python3`; `items/code/sparse_mla_chunked.py` must sit next to it for `--chunked` / `--tilebase`.
- Timing: 2 warm-up calls, then `--iters` (default 10) calls between two CUDA events; time = mean per call.
- Correctness: every variant's output is compared with `prod` (max |diff|, share of elements off by more than 2 % of
  max |prod|). Random FP8 KV (bytes 0x00-0x3f), random FP8 queries, softmax scale 1/16.

## Production context the shape mirrors (GLM-5.2)
- Model `${MODEL_DIR}`: GLM-5.2 MXFP4, MLA with 64 heads, kv_lora 512 + rope 64 (576 B FP8 KV per token per layer),
  DSA sparse attention with top-k 2048.
- Prefill: TP1 x PP4 (one rank per GPU, 64 heads per rank), chunk 8192 tokens, per-rank device KV pool about
  10.74 M tokens, one pool tensor per layer of about 6.2 GB.
