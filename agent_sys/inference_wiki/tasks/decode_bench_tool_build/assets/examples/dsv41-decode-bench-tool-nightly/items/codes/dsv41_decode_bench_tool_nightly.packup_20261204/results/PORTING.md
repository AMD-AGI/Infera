# PORTING: tool3 / tool2 from sglang 6be0d75ae (v0.5.23 11-11 image) to the nightly 5d521f0d2a (v1.0.0-rocm10-mi35x-20261201)
Sources: originals `maintainer/inproc_bench_20261125/sglang_inproc/{tool3_spec_step,tool2_perop}` and `common/` (untouched),
copies here `tool3_nt/`, `tool2_nt/`, `common/`. Engine source read: `../aklr_e2e/src_5d5/python/sglang` (5d521f0d2a).
Node layout built by `scripts/sync_kit_nt.sh` (KIT/{common,sglang_inproc/{tool3_spec_step,tool2_perop,presets}}).
Every change below is marked in code with a `5d521f0d2a` comment. [S] = static (code read), [G] = needed after a GPU run.
## Engine construction (tool3 bench/profile_decode.py Engine, tool2 dsv41/spec_dspark.py Spec) - scheduler.py:600-700, 1100-1320
1. [S] `TpModelWorker.get_memory_pool()` returns 3 values (+ `SamplingParamsPool`); DSPARK `alloc_memory_pool(..., sampling_params_pool=)`.
2. [S] After graph capture: `kv_cache_builder.prepare_hicache_staging(...)` when `token_to_kv_pool.post_capture_active`
   (before prewarm), then `prewarm_graph_pool_borrow()` (`model_executor/runner_utils/pool.py:177`) + `prewarm_sampling()` on a
   schedule stream (non-overlap: scheduler uses `schedule_stream`).
3. [S] After `finalize_startup_weight_load`: `refresh_deep_gemm_layout_memory_budget(runner, only_if_initialized=True)`.
4. [S] `build_kv_cache(...)` result has `sampling_params_pool`; the scheduler `admit`s every new prefill batch's reqs after
   `prepare_for_extend` (scheduler.py:5121) and `release`s at retirement (request_retirer.py:100). Bench does the same in its
   bootstrap / release (tool3) and Stepper init / close (tool2).
## CLI / ServerArgs (server_args.py:227-240 REMOVED_FLAGS)
5. [S] `--enable-dp-attention --dp-size N` removed -> `--attn-dp-size N` (dp_size stays 1). tool3 `server_cli` emits
   `--attn-dp-size`; `--attn-dp-size` added to OWNED_FLAGS. tool2 reads `attn_dp_size` (sglang_bench.local dp, model_bench, profile_decode).
6. [S] `--disable-cuda-graph` removed -> `--disable-decode-cuda-graph` (prefill graph already disabled by preset). tool3 emits it for
   `--disable-cuda-graph`; tool2 sets `args.disable_decode_cuda_graph` alongside its own `disable_cuda_graph` flag.
7. [S] `PINNED_SGLANG` = 5d521f0d2a (provenance only).
## Presets (presets/) - kernel dispatch must equal the serving D engine of v226nq
8. `dsv41_nt_d.env` = s3_pd_lib8 pd_envs + launch_nt1s E + go_*_nightly D env, minus PD/serving-only and the two Engram host-table
   envs PD_SGL10 strips. Node copy is named `sglang_inproc/presets/dsv41.env` (the name create_container.sh reads).
9. `t3_nt_d.args` / `t2_nt_d.args` = v226nq `cmd_d0.txt` engine flags (last-wins: mem 0.84, swa-prefix-tails 0) incl.
   `--engram-config {"placement":"cpu"}` (no spaces: args files split on whitespace), DSPARK block 5.
10. Container: nightly image (digest pinned via PINNED_DIGEST env on the node), Engram GTT overlay
   `${NFS_ROOT_B}/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py` bind-mounted read-only over
   `sglang/srt/layers/engram.py` (EXTRA_MOUNTS), as go_cluster_b_nightly.sh does for every engine.
## Known differences vs the serving D engine (not ported, by design)
- No `--disaggregation-mode decode`, no Mooncake, no GEM allocator LD_PRELOAD (KV pools in GEM BOs): memory placement only.
- Graph buckets: bench captures only the local batch (server: 1-8, 10..32 step 2, 40.. step 4, ...). For B in {8,16,24,32,40}
  the bench bucket is a server bucket, so the replayed kernels are the same shapes.
- Uniform B and L across DP ranks (server: Tp = max over ranks); synthetic random token ids.
## Additions (not ports; new options for this measurement)
11. tool3 `--synthetic-prefix-tail N` (bench/profile_decode.py `allocate_context`, `randomize_target_kv`, bootstrap): context
   L without a long real prefill. Each request's first L-N tokens (page-aligned down) are allocated by one extend batch with no
   forward (full KV only: DSv4 SWA is a per-request ring, allocator/swa.py `_swa_req_ring`), the request rows are freed, the
   target pools are filled with random bytes (tool2 randomize_kv rules), and the real request reaches those slots through the
   engine's prefix-hit path (`_prefix_kv_indices` -> tree_cache.prefix_device_indices, patched per rid). Only the last N tokens
   are really prefilled (DSPARK draft KV injected as in serving). Why: a single extend > ~64k rows overflowed an int32 GEMM
   argument on 6be0d75 (main() comment), and 40 x 300k real prefill per rank is impractical. Result fields
   `prefix_kv_source`, `synthetic_prefix_tail`, `synthetic_kv_bytes`. Performance data only.
12. tests/test_topology.py: two CLI assertions updated to `--attn-dp-size` (item 5).
13. Container-name guards also accept ${OWNER_TAG}-dsv41-* (team rule: containers ${OWNER_TAG}-dsv41-*).
14. common/lib.sh: no AITER_JIT_DIR override (serving engines use the image's prebuilt aiter JIT modules; /cache/aiter_jit forced a full rebuild).
15. [G] tool3 capacity check uses allocator.full_available_size() (5d521f0d2a hybrid SWA allocator available_size = min(full, swa) when the SWA is not a per-request ring; t3s2 died on it: 28160 SWA vs 67584 needed). Synthetic prefix: context allocated one request at a time, SWA peers released with allocator.free_swa.
16. [G] Per-step sampling rows: Scheduler._set_sampling_step_state (DecodeRows.build from SamplingParamsPool + sampling_info.set_step_state) before each forward (tool3 forward(), tool2 spec_dspark._forward). t3s3 died without it (sampling_info.temperatures None in dspark_accept_split.py:240).
17. [G] Synthetic prefix: after the tail extend allocates the row, each window sub-pool's evicted-seqlen cursor is set to the prefix length (req.kv.set_evicted_seqlen via tree_cache.window_retention), else retire_window_rows re-frees the already released SWA peers (t3p_b32_l128k: swa.py:696 assert).
18. [G] tool2 needs(): SWA requirement = one request's ISL (SWA pool sized by request cap and retired behind the window on 5d521f0d2a); the old ISL x CONC check blocked CONC >= 64 at ISL 32k (t2m_l32k).
