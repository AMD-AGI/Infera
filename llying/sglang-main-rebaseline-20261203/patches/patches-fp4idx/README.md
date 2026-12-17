# patches-fp4idx: MXFP4 DSA indexer K cache for GLM-5.2 P4D4

This ports sglang#53424 (`--enable-dsa-fp4-indexer`, head aa6ece5907) to our production shape: DCP1, a PP4 prefill
with HiCache L2, an attn-DP4 decode, PD over Mooncake, EAGLE/MTP K3, and page size 64 (checked in the c104
decode log). Target layers keep index-K in MXFP4 and score it with AITER's FlyDSL FP4 MQA-logits kernels. The NextN
draft keeps FP8.

Config: `config/B0bestixpggdf-fp4idx.env`. It mounts all 9 files on both roles. For each container path it first
drops any existing mount (this replaces the prefill's `patches-ix2/dsa_indexer_hip.py`). It then appends
`--enable-dsa-fp4-indexer` to `PREFILL_EXTRA_ARGS` and `DECODE_EXTRA_ARGS`.
New env switches: none.

Diffs:
- `sglang-fp4idx-on-22b626be16.diff` is the full diff against 22b626be16 and passes `git apply --check`.
- `sglang-fp4idx-delta-on-mounted.diff` holds only the FP4 changes on top of our mounted copies. The only
  pre-patched file is `dsa_indexer_hip.py`, which is identical in ix2 and ix3; this copy keeps #52629.

## Changes (paths relative to `python/sglang/`)

| file | function | why |
|---|---|---|
| kernels/ops/attention/dsa/fp4_index_hip.py | `aiter_has_fp4_mqa_logits`, `check_pool`, `_rowgroup_plan` | From #53424: probes the 4 AITER FP4 symbols, accepts DCP1 (no longer requires DCP-sharded index-K), and bounds the plan LRU. |
| same | `fp4_ragged_mqa_logits(row_align=)`, `LOGITS_ROW_ALIGN` (new) | Prefill logits get a row stride padded to 256 fp32 columns, as FlyDSL's FP8 logits have. The prefill top-k then takes the same packed v2 kernel as FP8. See "Prefill top-k fix". |
| srt/mem_cache/index_key_cache_hip.py | `dsa_fp4_index_k_wanted` (new) | One rule for both pools and layers: FP4 iff the flag is set, the GPU is gfx950, and the pool or layer is not the draft. |
| same | `validate_fp4_index_cache_config`, `Fp4IndexKeyCache.move` | #53424's validation (rejects FlexKV, the external linker, unified memory, HiCache L3, and breakable decode graphs), minus its DCP1 rejection of PD and HiCache, which this patch serves. `move` is the #53424 token move. |
| srt/mem_cache/memory_pool.py | `DSATokenToKVPool.__init__(index_k_fp4=)`, `get_dsa_state_layer_ids` (new) | Decides FP4 per pool instead of from the global flag. Publishes model layer ids for the `[payload x L, scale x L]` state list. |
| srt/mem_cache/kv_cache_configurator.py | `_build_dsa_kv_pool` | Passes `index_k_fp4=dsa_fp4_index_k_wanted(is_draft=is_draft_worker)`, so the draft pool is FP8. |
| srt/model_executor/pool_configurator.py | `_compute_dsa_indexer_cell_size(for_draft=)` | Sizes the target indexer at 68 B/token and the draft's at 132 B/token. |
| srt/mem_cache/static_kv_storage.py | `_static_state_entries` (plain DSA branch) | For FP4 pools, the DSA state carries layer ids (target ids x2, then the draft remapped to 78). Mooncake then pairs PP-stage entries with the PP1 decode by layer through `build_transfer_entry_pairs`. The base positional slice would mis-pair 22 live entries (see tests). FP8 pools are unchanged. |
| srt/speculative/base_spec_worker.py | `_can_pack_hicache_mtp`, `_packed_index_k_matches_target` (new) | With an FP4 target and an FP8 draft, the draft is not packed into the target's INDEXER host pool. It uses the existing DRAFT + DRAFT_INDEXER sidecar path instead. |
| srt/layers/attention/dsa/dsa_indexer.py | `_indexer_is_draft` (new), `Indexer.__init__` | Decides FP4 per layer. NextN = no `layers.<i<78>.` in the module prefix, because the draft's `layer_id` is 0. On FP4 layers it turns off the gfx950 fused FP8 decode indexer and the AITER fused FP8 writer, and keeps today's bf16 `k_norm`. RoPE and Hadamard stay as they are. |
| same | `forward_cuda`, `_write_index_k_cache` | Adds the FP4 decode/verify branch for RoPE indexers. Checks once per layer that the layer and its pool use the same format. The FP4 store uses the caller's `out_cache_loc`. |
| srt/layers/attention/dsa/dsa_indexer_hip.py | `init_indexer_hip`, `_check_fp4_indexer_layer`, `check_fp4_layer_matches_pool` | Validates per layer (heads %16, at most 64; dim 128). Allows RoPE + Hadamard indexers. Logs "MXFP4 index-K active on target layers" and "FP8 index-K kept on the NextN draft layer". |
| same | `fp4_rope_prologue_applies`, `fp4_rope_decode` (new) | Decode/verify prologue for GLM: `_get_q_k_bf16` (RoPE and Hadamard), then the MXFP4 key store, then `indexer_q_fp4_head_gate`. |
| same | `fp4_topk_paged`, `fp4_request_rows`, `_fp4_fixed_table_cols`, `fp4_dcp_gather_index_k` | From #53424 for DCP1: the row-group logits, then `metadata.topk_transform`, which is our #47872 Triton top-k. The prefill gather has no DCP. |

Prefill needed no new kernel path. `fp4_prefill` already uses `_get_q_k_bf16`, which applies RoPE and Hadamard.

## Prefill top-k fix (after the first prefill profile)

The B0bestixpggdf-fp4idx prefill trace (12 steps, kernel time) was slower than the FP8 trace:

| stage | index_elementwise, FP8 → FP4 | top-k, FP8 `topk_packed_kernel` → FP4 `coop_topk_kernel` |
|---|---|---|
| PP0 | 3 → 1111 ms | 277 → 932 ms |
| PP1 | 20 → 788 ms | 186 → 585 ms |
| PP2 | 69 → 789 ms | 195 → 623 ms |
| PP3 | 14 → 636 ms | 157 → 594 ms |

Cause: `fp4_ragged_mqa_logits` allocated its logits as `[rows, num_keys]`, so the row stride was `num_keys`, an
arbitrary integer. FlyDSL's FP8 `fp8_mqa_logits` pads the stride to 256 columns (AITER
`fp8_mqa_logits_kernels.py`, `aligned_size = 256`). The base `dsa_topk_backend.py` (22b626be16) sends a prefill to
the packed v2 top-k (`_topk_transform_v2_packed`) only when `logits.stride(0) % 4 == 0` (line 176). Otherwise it uses
the legacy `fast_topk_transform_fused`, which is the HIP `coop_topk_kernel`. In the indexer's row-chunked loop
(`dsa_indexer.py`, `_get_topk_ragged`, `batch_idx_list=batch_idx_chunk`), the legacy branch also builds
`attn_metadata.page_table_1[batch_idx_list]` (`dsa_topk_backend.py:203`). That is a `[chunk rows, max_len]` int32
gather, as large as the logits chunk, and it is the `index_elementwise_kernel<OpaqueType<4>>` in the trace (grid 1,048,120 × 128).

Fix: `fp4_ragged_mqa_logits` allocates `[rows, ceil(num_keys / 256) * 256]` and returns the `[:, :num_keys]` view.
The AITER FP4 prefill kernel already writes at `out.stride(0)` with 64-bit row offsets and bounds each store to the
row's window. The logits values do not change, and neither does the top-k, which is exact in both kernels; only tie
order can differ. The legacy branch and its gather are no longer reached. Nothing else changed.

Expected saving, from the FP8 trace's packed top-k time on the same shapes, in kernel time per 12 profiled steps:
PP0 about 1.77 s, PP1 about 1.19 s, PP2 about 1.22 s, PP3 about 1.07 s. That is roughly 90–150 ms per prefill step
per stage, and about 28% of PP0's non-NCCL kernel time.

Not done: a fused FP4 prefill indexer top-k "like `fp8_indexer_topk`". The base `litetopk_prefill`
(`fp8_indexer_topk` / `fp4_indexer_topk`) is CUDA SM100 only (`is_fp8_indexer_supported()` requires
`torch.version.cuda` and capability 10). `SGLANG_OPT_USE_PREFILL_LITE_TOPK` also defaults to False. So FP8 layers
on MI355 never take it. Our FP8 baseline is FlyDSL logits plus the packed v2 top-k, and this fix brings FP4 to that
same path and the same exact semantics. A gfx950 sampled-threshold kernel would be new kernel work. It could at most
save the logits write and the top-k read (about the packed top-k's 160–280 ms per stage), and it cannot be developed
without a GPU loop.

On `_fp4_fixed_table_cols`: our decode graphs (#48302 only picks DSA_DENSE vs DSA_SPARSE) already use a
`real_page_table` that is the full `req_to_token` width. Padding eager tables to that width therefore equals the
graph width, and no copy happens inside graphs. The logits width stays `block_tables.shape[1] * 64`, the same as FP8.

## Verified on the login node

- `ast.parse` passes for all files, and an ast scan found no undefined names.
- AITER 581579ab51 exposes `compute_prefill_schedule`, `flydsl_pa_mqa_logits_fp4_prefill`,
  `flydsl_pa_mqa_logits_fp4_rowgroup`, and `make_fp4_mqa_plan`. The rowgroup kernel requires `heads % 16 == 0` and
  `heads / 16 <= 8`, which 32 heads satisfy.
- `python3 tests/test_fp4idx_cpu.py` (pure Python) covers:
  - PD pairing for PP 20/20/20/18 against PP1 with GLM's 21 full layers.
  - Draft detection.
  - The HiCache packing gate.
  - Pool sizing: it reproduces the c104 sizes of 149.71 GiB and 2.22 GiB, and predicts 48,408 → 47,064 B/token,
    i.e. **+2.86%, about 3,466,240 decode KV tokens per rank**.
  - Config mounts: no two mounts on one path, and the flag appears once per role.

## Known risks / unverified

1. Nothing here has run on a GPU, including the AITER FP4 kernels inside decode CUDA graphs. The image is assumed
   to ship AITER at 581579ab51.
2. The decode loses the gfx950 fused FP8 indexer on target layers. FP4 decode runs as the unfused prologue plus the
   row-group logits plus Triton top-k, which may give back some or all of the decode-side gain. Prefill is the
   intended win.
3. The HiCache SIDECAR path (DRAFT + DRAFT_INDEXER) has not been run with a PP4 prefill. Watch the prefill attach
   log: it should now read `KV + INDEXER + INDEXER_SCALE` and must not say "packed MTP layers".
4. #53424 rejects HiCache and PD at DCP1 and gives no reason. This patch allows both.
5. Mooncake's positional `get_mla_kv_ptrs_with_pp` is unchanged. Only the layer-id path is used for FP4.
   `dsa_index_k_dcp_entries` (DCP relayout) is still FP8-only.
6. FP4 quantization of 32-head queries could lower top-k recall; `bench_fp4idx.py` measures this.
7. #53424's `indexer_prologue_hip.py` changes (Kimi NoPE draft-extend at DCP1, LoRA) were not taken. GLM does not
   use that file.
8. An eager table pad allocates `rows x ~16.4K` int32 per forward, about 4 MB.
9. The padded prefill logits are up to 255 columns wider per row. The chunk sizing in `_get_topk_ragged` still
   uses `num_keys * 4` bytes per row, so a chunk can exceed the 2 GiB ROCm budget by under 0.1% at chunked sizes.
   The FP8 FlyDSL path already does the same. The packed v2 top-k masks up to 3 columns ahead of each window in
   place, which are dead columns of another request.

## GPU test plan

**(a) 1-GPU kernel sanity, in the container with patches-fp4idx mounted:**

`python3 /home/liyingli/bench_agentx/sglang-main-20261203/scripts/bench_fp4idx.py`

It reports FP4 and FP8 top-2048 recall against an fp32 reference, logits correlation, and kernel milliseconds for:
- decode (next_n=1) and verify (next_n=4) at ctx 4K, 32K, and 128K;
- 8K-row prefill chunks over 16K and 64K prefixes.

It also checks that a full-width table gives the same logits. It exits 1 if FP4 recall is below 0.97 × FP8 recall.
Exit 2 means the AITER FP4 kernels are missing.

**(a2) 1-GPU prefill top-k bench** (old FP4 vs fixed FP4 vs FP8, plus recall against fp32):

`scripts/bench_fp4_prefill_topk.sh fp4topk-bench` (8192 rows over 16k/65k/262k/655k prefixes, with the prefill
mounts and env). It prints per-layer ms (logits and top-k) and the top-2048 recall of each path. It fails (rc 1) if
the padded logits differ from the unpadded ones, if the fix selects a different set, or if the fix loses recall. Expect
`old_topk=legacy_coop` and `fp4_fix_topk_ms` close to `fp8_topk_ms`.

**(b) P4D4 gate** (item kind `gate`: smoke, GSM8K, cold long-prefix) with `B0bestixpggdf-fp4idx.env`. Check:
- The decode log shows `KV Cache is allocated ... #tokens:` near 3.466M, up from 3,370,048 (about +2.9%).
- The prefill log shows "MXFP4 index-K active on target layers" and "FP8 index-K kept on the NextN draft layer". The
  attach line reads `KV + INDEXER + INDEXER_SCALE`, and the DRAFT/DRAFT_INDEXER sidecar log line appears.
- There are no Mooncake "item length mismatch" or "missing a transfer entry" errors.
- GSM8K and the accept length match B0bestixpggdf within noise.
- Then run a C104/C136 A/B against B0bestixpggdf. Profile the prefill to confirm mqa_logits time drops,
  that no `index_elementwise_kernel` remains next to the indexer, and that the top-k is `topk_packed_kernel`.
