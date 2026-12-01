# P7: D-side decode on vLLM's fp8_e4m3 KV layout (graphs, DSpark), HiCache and Mooncake checks - 2026-11-30

Overlay `overlays/p7_vllm_kvfmt_decode/` = P6 (`overlays/p6_vllm_kvfmt/`) + 2 small edits; same env
`SGLANG_DSV4_VLLM_KV_LAYOUT=1`; without the env every P6/P7 hunk is off (V4 baseline). n04-29 (openai, lent), containers
`yihou-inproc-kvfmt-p7a` (ROCR 2,3) and `yihou-inproc-kvfmt-p7b` (ROCR 0,1), both created by `docker_run_p7.sh`.
Tags: [FH] measured / read by me; [2H] inferred or from an earlier note.

## Result
1. **D decode / target verify / DSpark draft read the uniform (vLLM fp8_e4m3, 512 B/token, unit scale) pools in place
   through the vendored `_sparse_mla_fp8` under SGLang's own CUDA graphs** [FH]: decode, target-verify and draft graphs
   captured with the env on (non-spec and DSpark block 5), all `--full-step 32` points and all 4 graph sanity runs completed;
   op-level graph test: replay after in-place metadata rewrites == eager, bitwise.
2. **Decode step time, in-process, D preset TP2 DPA2 EP2, graphs (V4 -> P7)** [FH, section 3]:
   CONC 256 (128/rank) ISL 6,900: non-spec 30.62 -> 30.02 ms (mean of 2 runs each, -2.0%); DSpark (SIM acc 3.51)
   62.67 -> 58.47 ms (-6.7%; run-to-run spread 2.4 ms in both arms, ranges do not overlap).
   CONC 64 (32/rank) ISL 27,000 (1 run each): non-spec 19.64 -> 19.89 ms min (+1.3%), median 20.03 -> 20.01;
   DSpark 32.35 -> 30.03 ms (-7.2%). CONC 12 (6/rank) ISL 131,072: non-spec 11.89 -> 12.33 ms (+3.8%); DSpark fails in
   BOTH arms (FlyDSL int32 overflow in the kit's DSpark prefill bootstrap). ISL ~128k at CONC 64/256 does not fit the
   kit (its synthetic batch needs one SWA slot per context token), see section 3.
   Kernel traces (one eager step, rank 0): CONC 256 attention kernels 1,570 -> 972 us/step but the per-forward CSR build
   adds ~370 us (9 builds of ~9 small kernels); CONC 12 attention 508 -> 471 us + reduce 144 -> 164 us, CSR +~420 us.
3. **Token capacity +16.8% (non-spec) / +17.6% (DSpark target)** at the same mem-fraction [FH, section 4].
4. **Numerics** [FH, section 2]: decode attention vs fp32 rel_fro 0.065-0.069 (P7) vs 0.057-0.062 (V4 path), P7 vs V4
   0.033, no NaN; e4m3 saturation not exercised by the test rows. Generate / needle with decode graphs: P7 = V4 answers
   (391; primes; French candidate "Il fait beau aujourd'hui et nous irons au parc."; needle 48213), non-spec and DSpark (real acceptance: 3.90 vs 3.98 tokens/verify on 4 prompts).
5. **HiCache (P)**: no non-page-aligned backup/load occurs in our config [FH code read + in-process probe]: every SWA
   transfer is a concatenation of whole tree nodes (multiples of page 256, and 256 % swa_page_size == 0 is asserted),
   and the P7 probe (HiCache 1.5, write-through, device eviction, host load-back) logged 0 unaligned calls, ran to the
   end with the uniform SWA host pool in `page_aligned_only=True` mode. No HiCache code change needed.
6. **Mooncake**: all DSv4 transfers are page copies `ptr + page * item_len` with the prefill's item_len; uniform pages are
   unpadded 512-B rows. Needs the env + overlay on BOTH roles (layout string `uniform_fp8` is checked in the handshake),
   same page_size / layers / DSpark draft; not run (section 7).

## 1. What changed (P7 vs P6) and why decode was not graph-capturable before
P6's `_p6_forward_generic` (decode / target verify / draft extend / DSpark draft block all reach it: `_forward_attention`
-> `if _p6_enabled(pool)`, backend :3659) was already built from static-shape device ops: `combined_to_csr` (mask + sum +
cumsum + one Triton pack, capacity T x width, no host sync), the vendored `_sparse_mla_fp8` launch whose plan reads only host
metadata (`avg_topk = indices.numel() / C` = capacity), and fixed pool views. Two things blocked graph serving [FH code read]:
1. **Stale CSR across capture.** The per-forward CSR cache (`self._p6_csr`, keyed on the metadata tensors' identity) was reset
   only in the eager / breakable-graph entry points. SGLang's decode-graph capture runs eager warmups and then the capture on
   the SAME bucket metadata object, so the capture would hit the warmup's cache and record no `combined_to_csr` launch: replays
   would read the warmup's CSR forever (code read; P6 itself was never run under graphs, so this failure was not observed). P7 resets the cache at the top of `init_forward_metadata_in_graph` (backend :1732),
   which runs at the start of every captured forward (the same rule upstream applies to `_aiter_sparse_masked_indices`).
   The capture then records the CSR build, and every replay rebuilds it from the metadata buffers `copy_()`'d in place.
2. **DSpark draft q is e4m3.** `deepseek_v4_dspark.py:272-279` (image = 6be0d75) emits a unit-scale e4m3 `q_out` when
   `pool.uniform_fp8`; P6's generic path asserted bf16 q. P7 passes e4m3 q to the kernel's fp8-q branch with q_scale = 1
   (`_p6_inplace_sparse` :3321; driver `sparse_mla_fp8_fwd(q_scale=)` :410), i.e. vLLM's decode q format. The main model's q
   stays bf16 on HIP (P6 skipped its fp8-q branch), quantized per head in the kernel as in P6.
-1 / invalid entries: `combined_to_csr` keeps only entries with column < length and id in [0, rows), so -1 pads, -1 inside
the length and graph-padding rows (`_match_num_queries`, lengths 1 / ids 0) are handled; a row with no entry in either list
outputs 0 (sink only). DSpark draft pools: on HIP the draft pool is a `DeepSeekV4TokenToKVPool` with paged SWA (no ring:
`uses_draft_swa_ring()` is False on HIP), so the same env makes it uniform (log: 4 `uniform_fp8=True` lines per DSpark run =
target + draft per rank); its stores go through `set_swa_key_buffer_radix_fused_norm_rope` without q (upstream's Triton
uniform store) and its attention through the same generic path (`attn_backend.forward(..., compress_ratio=0)`).

| file (mount target under `sglang/`) | md5 | vs P6 |
|---|---|---|
| srt/layers/attention/deepseek_v4_backend_hip_radix.py | 58bf5fb0 | CSR-cache reset in `init_forward_metadata_in_graph`; e4m3 q -> `q_scale`; docstring (diff `p7_vs_p6_deepseek_v4_backend_hip_radix.diff` 7e4649e8) |
| srt/layers/attention/p4_vsmla/driver.py | 377257e6 | `sparse_mla_fp8_fwd(q_scale=)`: e4m3 q accepted (diff `p7_vs_p6_driver.diff` 5fc045a4) |
| srt/layers/attention/p4_vsmla/{sparse_mla_fp8_gluon,sparse_mla_gluon,__init__}.py | 3cdda146 / 9d2cad75 / 4bdff66d | unchanged (P4 vendored) |
| srt/models/deepseek_v4.py | 259bb07e | unchanged (P6) |
| srt/mem_cache/deepseek_v4_memory_pool.py | 91948ee9 | unchanged (P6) |
| srt/model_executor/pool_configurator.py | 8e5f5308 | unchanged (P6) |
| kernels/ops/attention/fused_qk_norm_rope_store.py | 34c29082 | unchanged (P6) |
| srt/mem_cache/memory_pool_host.py | 5e2b434b | NEW, logging only (`SGLANG_P7_HICACHE_LOG=1`), base 6be0d75 7a8632cf in `base6be/`; NOT needed for serving |
Node copy `/data/yihou/moefix_20261130/kvfmt_decode/p7_vllm_kvfmt_decode/` and the in-container mounts have the same md5s
(checked for backend / driver / memory_pool_host).

## 2. Op-level check [FH] (`op_test_p7.py`, `results/op_test_p7.json`, container p7a GPU 2)
Decode-shaped: H 64, head 512; SWA list width 128 (lengths 1..128, -1 past the length); top-k list width 512 into a 4.6M-row
compressed pool (2.36 GB, ADDR64), ~5% -1 inside the length; T = 64 / 128 / 640 (= 128 x DSpark block 5). V4 arm =
the current decode path for 64 heads (`_fold_lengths_into_index_lists` + `aiter_sparse_decode_fwd` = `pa_decode_sparse` on V4
584-B rows); P7 arm = `B._p6_forward_generic` on 512-B uniform rows; reference = fp32 attention over the bf16 rows before
quantization (up to 32 sampled rows per case). Rows: RMS-normed random rows with 4 lanes x60; no lane exceeded 448
(`sat_frac_swa` 0.0), so e4m3 saturation was NOT exercised.

| case | P7 vs fp32 rel_fro | V4 vs fp32 rel_fro | P7 vs V4 rel_fro | V4 us | P7 us (CSR cached) | P7 us (+CSR build) |
|---|---|---|---|---|---|---|
| T64 swa | 0.0658 | 0.0579 | 0.0330 | 80.4 | 48.7 | 131.8 |
| T64 topk | 0.0663 | 0.0577 | 0.0338 | 118.9 | 60.0 | 240.8 |
| T128 swa | 0.0673 | 0.0593 | 0.0332 | 80.6 | 47.7 | 133.6 |
| T128 topk | 0.0691 | 0.0617 | 0.0333 | 91.6 | 60.0 | 242.3 |
| T640 swa | 0.0647 | 0.0573 | 0.0328 | 82.2 | 48.3 | 131.2 |
| T640 topk | 0.0689 | 0.0604 | 0.0336 | 176.3 | 60.2 | 247.0 |
No NaN in either arm. Stored rows alone (no attention) vs bf16: V4 rel_fro 0.02656, uniform 0.02661, uniform NaN 0.
P7's attention error vs fp32 is 0.007-0.009 (rel_fro) above V4's in every case. Both arms show max_abs 44-82 / max_rel
92-555 vs fp32 on the sampled rows (same order in both arms; not examined further).
e4m3 q (DSpark draft) vs bf16 q, same lists: rel_fro 0.046-0.048; e4m3 q vs fp32 0.064-0.071.
The CSR build is per forward and per list, not per layer: one SWA CSR per forward, one top-k CSR per index-source rewrite
(DSv4.1-Flash: index sources at layers 2, 8, 14 (c2) and 20, 24, 28, 32, 36 (c1), from the tool2 layer table), reused by
the layers below each source. Per-call timings above are eager (launch overhead included).

**Graph check** [FH]: `_p6_forward_generic` captured in a `torch.cuda.CUDAGraph` (after 2 eager warmups, cache reset as
`init_forward_metadata_in_graph` does), then the index/length buffers and q rewritten in place (new ids, 20% -1 inside the
length, 8 zero-length rows): replay output == eager output on the new metadata, bitwise, for swa and swa+topk; the replay
output changed vs the first replay; no NaN; zero-length rows output exactly 0.

## 3. In-process decode, tool2 `--full-step 32` (SGLang's own decode graphs), D preset [FH]
Preset `dsv41_p2_tp2_dpa2_ep2.args` (TP2 DPA2 EP2, shared-experts fusion, mem 0.85) +, for DSPARK, `dsv41_dspark.args`
(block 5, max-running 256, graph max bs 128) with the CI SIM env (acc 3.51). Prefill-only P3/P4/P5 env set in both arms.
Synthetic random KV. "min" = fastest synced step of 32 (tool2's number), "med" = median of steps 3..34.
| shape (per engine; per rank) | mode | V4 min / med ms | P7 min / med ms | P7 vs V4 (min) | points |
|---|---|---|---|---|---|
| ISL 6,900 x CONC 256 (128/rank) | non-spec | 30.601 / 30.791; 30.633 / 30.830 | 29.953 / 30.225; 30.084 / 30.248 | -2.0% (means 30.62 -> 30.02) | d_v4_s1, d_v4_s1r / d_p7_s1b, d_p7_s1r |
| ISL 6,900 x CONC 256 | DSpark | 61.495 / 61.864; 63.847 / 64.305 | 59.655 / 59.931; 57.278 / 57.577 | -6.7% (means 62.67 -> 58.47) | s_v4_s1, s_v4_s1r / s_p7_s1b, s_p7_s1r |
| ISL 27,000 x CONC 64 (32/rank) | non-spec | 19.636 / 20.026 | 19.887 / 20.005 | +1.3% (median -0.1%) | d_v4_s2b / d_p7_s2b |
| ISL 27,000 x CONC 64 | DSpark | 32.351 / 32.781 | 30.028 / 30.502 | -7.2% | s_v4_s2b / s_p7_s2b (+ s_p7_s2 at ISL 28,600: 29.315) |
| ISL 131,072 x CONC 12 (6/rank) | non-spec | 11.885 / 12.026 | 12.333 / 12.473 | +3.8% | d_v4_s3 / d_p7_s3 |
| ISL 131,072 x CONC 12 | DSpark | fails (both arms) | fails (both arms) | - | s_v4_s3 / s_p7_s3: `struct.error: 'i' format requires ...` in a FlyDSL launch during the kit's DSpark prefill bootstrap |
DSpark phase split (CUDA events): CONC 256 draft 4.60 / 4.64 -> 4.63 / 4.56 ms, verify 56.29 / 58.61 -> 54.43 / 52.13 ms;
CONC 64 draft 2.40 -> 2.46, verify 29.48 -> 27.12 ms. The DSpark difference is in verify (the target forward over 5 tokens
per request), not in the draft. Spread: the non-spec S1 repeats agree within 0.13 ms per arm; the DSpark S1 repeats differ by
2.4 ms in each arm (P7 got faster, V4 slower on the repeat, opposite run order), so the DSpark delta has a large error bar.
Raw: `results/summary.tsv` (collect_p7.py), node `work/iterations/<point>/runtime.log`.

**Where the time goes (kernel traces, `--trace`, one eager step, rank 0; `results/trace_diff_p7.txt`)** [FH]:
| kernels per step (us) | CONC 256 V4 | CONC 256 P7 | CONC 12 V4 | CONC 12 P7 |
|---|---|---|---|---|
| sparse attention (V4: aiter `_sparse_mla ... FP8_DSV4_MLA`; P7: `_sparse_mla_fp8`), 40 calls | 1,570.5 | 971.7 | 507.8 | 471.0 |
| split-K reduce | 0 | 0 | 143.9 | 163.8 |
| index prep (V4: `_mask_indices_by_length` 9x; P7: `combined_to_csr` = compare / and / reduce / cumsum (rocprim) / pack / copies / fill, 9 builds) | 20.9 | ~369 | 24.9 | ~424 |
| store (`fused_k_norm_rope_flashmla` KVLayout 0 -> 3) | 242.1 | 227.7 | 232.3 | 232.3 |
NCCL / allgather kernels also differ between the two traces (+1.2 to +3.1 ms); in an eager trace those include waiting for
the other rank, so they are not attributed to P7. The CSR build is the cost P7 adds; at CONC 12 it is larger than the
kernel saving, which matches the +0.45 ms measured there (not proven to be the only cause).

**ISL ~128k at CONC 64 / 256 does not fit the kit** [FH]: tool2 maps every context token of its synthetic batch to an SWA
slot (`model_bench.py` `needs()`: SWA want = pages(ISL) x conc, :374-378), while the SWA pool is sized for serving (cap mode,
917,760 slots/rank non-spec, 968,448 DSPARK, both arms). At ISL 131,072 it reports `[BLOCKED_CAPACITY] max fitting CONC 12
(SWA)` (non-spec, both arms; DSPARK 14): points d/s_{v4,p7}_128k. ISL 28,600 x CONC 64 passed the kit check but ran out of
SWA slots in `prepare_for_extend` (d_*_s2). So the measured shapes are S1 ISL 6,900 x CONC 256 (128/rank, the serving
running-per-rank range), S2 ISL 27,000 x CONC 64 (32/rank), S3 ISL 131,072 x CONC 12 (6/rank). In serving the SWA pool holds
only window tails, so this is a kit limit, not a P7 limit. The sparse attention reads a fixed 128 + 512 keys per query
whatever the context; the indexer (not changed here) scales with context.

## 4. Token capacity (max_total_num_tokens per rank, same mem-fraction 0.85, same node) [FH]
| config | V4 | P7 | change |
|---|---|---|---|
| non-spec (d_*, `bytes_per_full_token` 1632.50 -> 1450.00, swa_fixed 20.00 -> 17.50 GB) | 43,014,400 | 50,258,432 | +16.8% |
| DSPARK (s_*, target pool; draft pool also uniform) | 38,573,568 | 45,361,152 | +17.6% |
(P6 README: P-side preset at mem 0.80 32,486,144 -> 38,423,296, +18.3%.) SWA slots are the same in both arms (917,760 /
968,448): the SWA pool is sized by request count, so the 12.3% byte saving there frees memory for the full pool.

## 5. Generate / needle sanity with decode graphs [FH]
`sanity_p7.sh` = P6's 3 prompts + 5,099-token needle, greedy, 64 new tokens, infer_engine generate (single engine; the
kit has no P+D flow), D preset + `--mem-fraction-static 0.80`, decode CUDA graphs ON (P6's sanity was eager).
| run | arm | answers (17*23; first primes; French; needle) | graphs captured | max_total_num_tokens |
|---|---|---|---|---|
| g_v4 | V4 | 391; 2, 3, 5, 7, 11, 13, (cut at 64 tokens); French*; 48213 | decode | 33,824,768 |
| g_p7 | P7 | 391; 2, 3, 5, 7, 11, 13, (cut); French*; 48213 | decode | 39,930,368 (+18.1%) |
| g_v4_ds | V4 + DSpark (real acceptance) | 391; 2, 3, 5, 7, 11, 13, (cut); French*; 48213 | decode, verify, draft | 29,607,936 |
| g_p7_ds | P7 + DSpark (real acceptance) | 391; 2, 3, 5, 7, 11, 13, (cut); French*; 48213 | decode, verify, draft | 35,284,992 (+19.2%) |
*French: all 4 runs hit the 64-token limit still reasoning; each names "Il fait beau aujourd'hui et nous irons au parc." as
its first candidate (as in P6).
DSpark acceptance on these 4 prompts: P7 195 tokens / 50 verifies = 3.90, V4 195 / 49 = 3.98 (one prompt 3.56 vs 3.76).
The reasoning text differs between arms after tens of characters (as in P6); run-to-run determinism of either arm was not
measured. `uniform_fp8=True` lines: g_p7 2 (one per rank), g_p7_ds 4 (target + draft per rank), V4 runs 0.

## 6. HiCache on P: non-page-aligned backup/load?
**Code** [FH, 6be0d75]:
- Only the SWA host region changes behaviour under P7: `_dsv4_region_page_aligned_only` (hybrid_pool_assembler.py:579-582)
  is True for layout `"uniform_fp8"` (False for `"v4"`). The c1/c2 compressed regions, their indexer regions and the extra
  regions are built with `page_aligned_only=True` for EVERY layout (hybrid_pool_assembler.py:671-681, 728-739), so P7 does not
  change them; this model has no C4/C128 regions (layer table: c0/c1/c2 only).
- `DeepSeekV4PagedHostPool.backup_from_device_all_layer` / `load_to_device_per_layer` take the token path (and raise when
  `page_aligned_only`) only if `host_indices.numel() % slot_page_size != 0` or the device count is (memory_pool_host.py:527-535,
  625-637); for SWA `slot_page_size = kvcache.swa_page_size` (assembler :880).
- SWA transfer indices are concatenations of whole tree nodes' SWA values: BACKUP_HOST `torch.cat` of the unbacked nodes'
  values, LOAD_BACK `torch.cat` of host-only nodes' host values (unified_cache/components/swa.py:1121-1186). A node's SWA value
  covers `[live_start, end)` with `live_start = max(start, window_start)`, `window_start` asserted page-aligned (:392-397),
  leaf caps split at page multiples only (:599-607), insert span `len(key) // page_size * page_size` (:568-571). With
  `page_size` 256 and `page_size % swa_page_size == 0` asserted at pool init (deepseek_v4_memory_pool.py:1190), every SWA
  transfer count is a multiple of 256, hence of swa_page_size: the page path, never the token path.
**Test** [FH] (`hicache_probe_p7.py` via `hicache_p7.sh`, P-like engine TP2 DPA2 EP1 nofuse, `--enable-hierarchical-cache
--hicache-ratio 1.5` (write_through, page_first, kernel io), `--max-total-tokens 262144` so a second prompt set evicts the
first; 24 random-token prompts of 6,000-30,000 tokens, none a multiple of 256; 6 rounds: insert A, A + 37 tokens, insert B,
B again, A after B, A + 101 tokens; overlay `memory_pool_host.py` with `SGLANG_P7_HICACHE_LOG=1` logs the first call of every
(pool, kind, aligned) key):
| run | SWA host pool page_aligned_only | unaligned calls logged | load-back calls seen | probe finished |
|---|---|---|---|---|
| h_p7b (P7) | True | 0 | yes (swa, c1, c2 + indexers, `kind=load`) | yes (`ok: true`) |
| h_v4b (V4) | False | 0 | yes | yes |
Prefix hits were the same in both arms except 2 of 144 requests (`results/hicache/*/result.json`; e.g. r2 request 2: 5,632
P7 vs 0 V4). Example log line (P7): `[P7 hicache] pool=swa kind=load aligned=True page_aligned_only=True slot_page_size=256
host_n=256 dev_n=256`. (A first attempt, h_p7 / h_v4, never started: its engine collided with the concurrent sanity engine
on the host network's default port_base 30234; re-run on `--port 32000`.)
**Conclusion**: in our config alignment holds; no uniform token-granular copy was written. If a future config made SWA
transfers non-page-multiple, the uniform pool would raise ValueError (fail loudly), not corrupt data; the fix then is a
512-B-per-token copy (a token is one contiguous range at `(slot % page_slots) * 512` of its page row). L3 storage keys carry
no layout (hicache_storage.py:882 TODO): only relevant if an L3 backend is shared between V4 and P7 servers (not our config).

## 7. Mooncake P -> D transfer of uniform_fp8 pages (code read, 6be0d75; not run)
Path [FH]: `prefill.py:367` / `decode.py:839` set `kv_args.kv_layout = get_pd_kv_layout(pool)` = `pool.pd_kv_layout()`,
which returns `"uniform_fp8"` when `pool.uniform_fp8` (pool overlay :1892-1895). KV regions: `get_kv_transfer_buf_infos(storage)`
(+ the draft pool's `get_contiguous_buf_infos()` appended, prefill.py:396-419) -> per compressed layer buffer (c1, c2) and per
indexer buffer: `ptr = buf.data_ptr()`, `len = buf.nbytes`, `item_len = buf[0].nbytes` = one physical page row
(memory_pool.py:1416-1424). State regions (`setup_state_kv_args`, utils.py:1809-1875): SWA per SWA layer (target + DSpark draft
SWA layers) with `item_len = buf[0].nbytes * (swa_page_size / swa_kv_page_size)` (memory_pool.py:1685-1702) plus the
compress-state rings; window state indices are pages, cut to the decode's newest pages (`align_window_tails`, utils.py:465-481).
Mooncake copies `src_ptr + page * item_len` -> `dst_ptr + dst_page * item_len` with the PREFILL's item_len
(`_kv_layout_mismatch` docstring, mooncake/conn.py:958-967). No step interprets bytes inside a page. For the uniform pool a page
row is `page_size x 512` contiguous e4m3 bytes, no padding (`DeepSeekV4UniformFP8KVPool.create_buffer`, pool :422-436), so
item_len = 256 x 512 = 131,072 B for c1 and SWA pages of 256 slots, 128 x 512 = 65,536 B for c2 (page 256 / ratio 2).
What must hold for P -> D page transfer:
1. Both roles run with `SGLANG_DSV4_VLLM_KV_LAYOUT=1` and the P7 overlay (pool + configurator + backend), kv-cache dtype
   fp8_e4m3 (the DSv4 default): `kv_layout` strings must be equal or the handshake raises (common/conn.py:1475-1484); it is
   also in `kv_layout_signature` (utils.py:356-377). A mixed pair (one role V4) is refused, not silently mis-copied.
2. Same `page_size` (256), same `swa_page_size`, same layer set and PP/attention-TP layout on both roles, and the same
   DSpark draft (its SWA layers are extra state entries; `check_state_wire` pairs entries by position): then every item_len
   matches; `_kv_layout_mismatch` / the state-stride check reject a peer whose page stride differs.
3. Row r of page p sits at byte `p * item_len + r * 512` on both sides (no page pad; `_p6_rows` asserts a contiguous
   `[pages, page_size*512]` buffer), so a page copy preserves token rows; the decode reads them through global row ids =
   slot ids, the same mapping the prefill wrote.
4. Indexer pools are layout-independent (unchanged by P6/P7) and keep their own item_lens.
Not checked: an actual Mooncake transfer, the NIXL / Mori backends, and the decode-side offload / retraction-backup paths
(not used in our D config).

## 8. Serving wiring for s3_pd_lib3 (P and D)
Copy `overlays/p7_vllm_kvfmt_decode/` to the serving node's NFS (crusoe: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/`).
`PD_VOLS` is applied to every engine container (lib3 :172-174), so P and D get the same mounts:
```bash
O=$N/overlays/p7_vllm_kvfmt_decode; D=/sgl-workspace/sglang/python/sglang
OV="$O/deepseek_v4_backend_hip_radix.py:$D/srt/layers/attention/deepseek_v4_backend_hip_radix.py \
 $O/p4_vsmla:$D/srt/layers/attention/p4_vsmla $O/deepseek_v4.py:$D/srt/models/deepseek_v4.py \
 $O/deepseek_v4_memory_pool.py:$D/srt/mem_cache/deepseek_v4_memory_pool.py \
 $O/pool_configurator.py:$D/srt/model_executor/pool_configurator.py \
 $O/fused_qk_norm_rope_store.py:$D/kernels/ops/attention/fused_qk_norm_rope_store.py"
PD_VOLS="$OV" \
PD_P_ENV="SGLANG_DSV4_VLLM_KV_LAYOUT=1 SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_USE_AITER_MOE_GU_ITLV=0 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1" \
PD_D_ENV="SGLANG_DSV4_VLLM_KV_LAYOUT=1 SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000" ...
```
(= go_np1d3.sh's OV, which mounts the P5 backend / p4_vsmla / model, plus the 3 P6 files; `$D` there is `.../sglang/srt`, so
drop one `srt/` if reusing that variable). No new server flag: `--kv-cache-dtype` defaults to fp8_e4m3 for DSv4 (pass it
explicitly to be safe on both roles); P keeps `--enable-hierarchical-cache --hicache-ratio 1.5`. Do not mount
`memory_pool_host.py` (logging only) unless the HiCache log is wanted (`SGLANG_P7_HICACHE_LOG=1`). Check in the logs:
`[P6 vllm kv layout] uniform_fp8=True` on every P and D rank (DSpark: twice per rank), and no "KV layout mismatch".
The D token capacity rises (section 4), so D `--max-running-requests` / graph max bs can be revisited after a first run.

## 9. What remains
- PD e2e: not run. Next: an s3_pd_lib3 round with the wiring of section 8 (P and D), checking the handshake layout line,
  P HiCache hit/load-back counters, and D capacity / running requests.
- CSR build cost: ~370-420 us per decode step (9 builds of `combined_to_csr`, ~9 small kernels each). A single fused
  count + scan + pack kernel (vLLM's ragged builder is 3 launches) or building the CSR once in `init_forward_metadata_in_graph`
  is the obvious next change; gain not measured. At CONC 12 P7 is +3.8% slower today.
- ISL ~128k at CONC 64/256: not measurable with tool2 (SWA slot per context token); needs either a kit change (SWA slots for
  the window tail only) or a serving run. DSpark at ISL 131,072 fails in the kit in both arms (FlyDSL int32 overflow).
- Numerics: P7 decode attention error vs fp32 is ~0.008 rel_fro above V4's (vLLM's decode format and kernel); e4m3 saturation
  (|K| > 448) not exercised; P6's JIT-store max_rel 0.865 vs fp32 (verify.md) still not examined.
- The DSpark S1 delta (-6.7%) rests on 2 runs per arm with 2.4 ms spread; more repeats would narrow it.
- `swapab` (V4 small-batch 16-head kernel) is skipped for 512-B rows; not relevant at 64 heads/rank (DPA) but would be at TP>1
  attention.
- Mooncake transfer, NIXL/Mori, decode offload/retraction-backup paths: code-read only / not checked.

## Files and housekeeping
Local `research/q20261130/kvfmt_decode/` (md5, first 8): op_test_p7.py cb12832c (the node copy that ran, 64f2524d, differs only
in two comments about saturation), hicache_probe_p7.py b4f1d98c, collect_p7.py 0cb1fd87, trace_diff_p7.py 32e3a58b,
round_p7.sh c3218757, queue_p7.sh 9176c9c9, sanity_p7.sh eebc3673, hicache_p7.sh f67bc7c4, docker_run_p7.sh 07870c8d,
launch_round2.sh 90664447 / launch_round3.sh b384050e / launch_round4.sh 9b7501ac / launch_round5.sh ac59817e (node copies
identical); results/ (op_test_p7.{json,log}, summary.tsv, trace_diff_p7.txt, round_p7.status, sanity/*/result.json,
hicache/h_{p7b,v4b}/result.json, hicache_log_h_{p7b,v4b}.txt); src6be/ (6be0d75 copies read for sections 1/6/7).
Node `/data/yihou/moefix_20261130/kvfmt_decode/`: work/iterations/<point>/ (provenance, runtime.log, trace.json for t_*),
r_*.log, cache_sgl/ (copy of ../cache_sgl, so all writes stay here).
Containers created: `yihou-inproc-kvfmt-p7a` (ROCR 2,3), `yihou-inproc-kvfmt-p7b` (ROCR 0,1), left running (`sleep`);
`yihou-inproc-kvfmt-a` / `yihou-inproc-attn-p5` untouched. Run-control incidents: (1) a timed-out ssh left a remote waiter
alive, which later started a duplicate round-2 queue; the duplicate queue and its two points (d_p7_s1, s_p7_s1) were stopped
by PID within ~1 min (python ranks killed via `docker exec <ctr> kill <pid>`; they had not reached the GPUs' timed phase), and
both points were re-run as *_s1b. (2) The first HiCache probes (h_p7, h_v4) collided on the default port and never started.
Deletions: two empty files I had just created inside src6be/ (wrong source paths), and `/tmp/yihou_dspark.py`, a temp file I
had created seconds earlier in the same command (outside a yihou dir: a rule slip, no other content involved). Not deleted,
outside the allowed dirs: `/tmp/yihou_kvfmt_trace_diff.txt` on the local machine (a `tee` copy of results/trace_diff_p7.txt).
