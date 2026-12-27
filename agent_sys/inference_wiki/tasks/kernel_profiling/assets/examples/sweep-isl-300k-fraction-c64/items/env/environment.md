# Environment (placeholder form)

| item | value |
|---|---|
| node | <node-A>: 1 node, 8x AMD MI355X (gfx950), shared host (other containers may hold GPUs regardless of the batch scheduler) |
| image | `${IMAGE}` = ROCm image built from the team SGLang branch `dev_glm52_0907` + team PR #51 + #50; pin by digest in your own run |
| container | `${CONTAINER}` (one container for all six points) |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}` |
| bench | in-process decode bench `sglang_decode_internal_bench_and_profiling` (`bench/profile_decode.py`, `scripts/run_decode.sh`) at `${BENCH_DIR}`; `--input-len-spec` from bench commit bce29162; this packup at commit 4676ec90 |
| bench tests | `python3 -m pytest tests -q` -> 60 passed, 40 subtests passed |
| topology | TP8, EP1 (`--moe-a2a-backend none`), DP attention dp=8 (attn_tp_size 1), local batch 8 |
| speculative | EAGLE steps 5 / draft tokens 6 / topk 1, simulated acceptance 3.61 (one scalar per iteration) |
| KV | fp8_e4m3, synthetic physically initialised prefix, radix cache off |
| DSA backends requested | decode flydsl, prefill flydsl, topk aiter (FlyDSL declined; the executed fallback, TileLang, is inferred from the dispatch code, not logged; see README) |
| fusions | `--enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope` |
| memory | `--mem-fraction-static 0.85`, peak allocated 236.0 GB at every point |
| dates | 2026-09-15/16 |
| access | ssh to the node, membership of docker/video/render groups; no secrets |
