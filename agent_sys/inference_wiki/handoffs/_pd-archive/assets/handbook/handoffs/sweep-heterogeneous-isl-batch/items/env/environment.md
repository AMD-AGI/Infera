# Environment (placeholder form)

| item | value |
|---|---|
| node | <node-A>: 1 node, 8x AMD MI355X (gfx950), ROCm driver 6.14.14, kernel 6.8.0; shared host (containers on it ignore the batch scheduler) |
| image | `${IMAGE}` = ROCm image on base `lmsysorg/sglang:v0.5.18-rocm720-mi35x`, SGLang team branch `dev_glm52_0907` at 56fae0a51 + team PR #51 + #50, aiter at 2c71811b (unpatched); python 3.10.12, torch 2.9.1+rocm7.2.0; pin by digest in your own run |
| container | `${CONTAINER}` (one container for all GPU points) |
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}`; `max_position_embeddings` 1048576 (why ISL 300000 is legal), `index_topk` 2048, `num_attention_heads` 64 |
| bench | in-process decode bench `sglang_decode_internal_bench_and_profiling` at `${BENCH_DIR}` (`bench/profile_decode.py`, `bench/isl_spec.py`, `bench/topology.py`, `bench/batch_state.py`, `scripts/run_decode.sh`, `scripts/verify_point.py`); feature commit bce29162, packup commit 41020f5f |
| CPU tests | host python 3.13.13, no venv, no GPU, no sglang: `python3 -m pytest tests -q` -> 60 passed, 40 subtests passed |
| topology | TP8, EP1 (`--moe-a2a-backend none`), DP attention dp=8 (attn_tp_size 1) |
| speculative | EAGLE steps 5 / draft tokens 6 / topk 1, simulated acceptance 3.61 (one scalar per iteration, broadcast) |
| KV | fp8_e4m3, synthetic physically initialised prefix, page size 64, speculative reserve 12 tokens per request |
| DSA backends requested | decode flydsl, prefill flydsl, topk aiter; FlyDSL declines 64 local q heads; executed fallback not logged (TileLang inferred from the dispatch code) |
| fusions / memory | `--enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope --mem-fraction-static 0.85` |
| upstream re-read (2026-11-02) | local SGLang checkout on release/v0.5.15 (0b3bb0cbe3): `dsa_backend.py` derives `max_seqlen_k` from `seq_lens.max()` (lines ~736-746); `spec_utils.py::generate_simulated_accept_index` broadcasts one sampled `simulate_acc_len` with `sim_accept_index[:, :simulate_acc_len]` |
| dates | feature + verification runs 2026-09-15 |
| access | ssh to the node, membership of docker/video/render groups; no secrets |
