# Code in this handoff

These are the teammate's benchmark tools, copied unchanged. They are not a fix: no fix was implemented.

## bench_sparse_mla.py
What: microbenchmark of the SGLang DSA sparse-MLA prefill forward at GLM-5.2 TP1 prefill shapes (64 heads,
D_V 512, rope 64, FP8 KV of 576 B per token, top-k 2048). Compares `prod` (the autotuned production call) with the
single-pass kernel at explicit configs, the head-blocked fused kernel (also with int32 page offsets), split-K 1 / 2,
and with `--chunked` / `--tilebase` the two workaround kernels. Prints ms, effective TB/s, ratio vs prod, max |diff|
and the share of elements more than 2 % off.
Why: to separate config, locality and tensor-size effects on the kernel at the production shape.
How: run inside the serving image on one GPU (see `../command`); `--pool-gb` sets the pool tensor size,
`--scatter-run` the placement of each request's tokens, `--mode overlap|uniform` the index distribution.
For a new model: change the shape arguments, the `DV`, `DT`, `DIM` constants and the kernel module import.

## sparse_mla_chunked.py
What: two Triton variants of the single-pass split-dim kernel.
- `sparse_mla_fwd_chunked`: the pool passed as up to 4 views of <= 2 GiB, each a pointer object exposing
  `data_ptr()` and an honest `ptr_range()`; every KV tile is loaded once per view with a mask and the byte tiles are
  OR-ed. Result on GLM-5.2: correct, slower at 6.2 GB, fails above 4 views.
- `sparse_mla_fwd_tilebase`: row-sorted indices, the tile's minimum row as a scalar base plus 32-bit offsets, with
  (`claim=True`) or without a claimed 2 GiB range. Result: claimed = wrong output; unclaimed = correct, x1.03, but
  needs a 0.303 ms sort that is outside the timed call (net no gain).
Why kept: they document what does not work and show how to pass a pointer object with a custom `ptr_range()` to a
Triton kernel on the AMD backend.
