# AKLR 5-op combined pass on v3-221: serving coverage on D, and the fix plan (offline, 2026-12-05)

Inputs (all read-only): `/shared_nfs/yihou/aklr_node_20261204/results_v3-221/` (combined log, pd tables, validate
report + measured schemas), the D server logs of runs `s16-{alf3,aln3,alm3}-2p1d4-stickyp2-mr1024-m085d084`
(AKLR_TRACE=all lines extracted to `cov/{alf3,aln3,alm3}.d0.aklr.txt`), merge `local/dsv41-all` c5d8d2ae, SGLang
297e54fd source (`sgl_cmp/297e54fd`). Derived tables: `cov/points_by_contract.txt` (D's traced Points per contract,
scenario, reason), `cov/schema_workloads.txt` (each PR schema's workloads with the speedup/accuracy validation wrote).
Tags: [log] read from a log/trace; [code] read in source; HYPOTHESIS = not verified.

How to read the counts: the trace logs each distinct (contract, Point, kernel, reason) once per process, and D has
4 DP ranks, so every count in the run tables is (distinct Points) x 4 [code `aklr/core/runtime/dispatch/_trace.py:47-51`;
log: 4 pids]. CUDA graph replays log nothing; decode Points are the graph capture sizes. Rows on D = graph batch x 6
(verify) or x 5 (DSpark draft) [log].

## 0. Result context (single runs, c320 FAST 1200 s, same node)

| metric | off (PR ops disabled) | on | main (AKLR main 43c6b8b4, no PR) |
|---|---|---|---|
| tok/s/GPU | 188,346 | 191,585 (+1.7%) | 190,293 (+1.0%) |
| TPOT p50 / p90 ms | 9.74 / 10.83 | 9.20 / 10.84 | 9.56 / 10.94 |
| interactivity p50 | 84.39 | 87.85 (+4.1%) | 85.97 |
| D step median, running 21-40 | 33.54 ms | 31.92 ms (-4.8%) | (not extracted) |

off and main should differ by nothing that serves on D (main's fused_moe / sparse_decode schemas serve no D Point in
either trace [log]); they differ by 1.0% tok/s/GPU, so the run-to-run spread is about that size (one pair, not measured).
D running per rank: mean 24.1-24.7; steps in bins 1-20 / 21-40 / 41-64 = 1392 / 2641 / 123 (on) [log decode_steps_b20].

## 1. Per PR contract: what D called vs what the schemas hold

Captured rows on D [log]: decode verify rows 6..48 step 6, 60..192 step 12, 240, then 264..1536 (graph bs up to 256);
the schemas list rows 6..240 only (bs 1-40, our target bins) [cov/schema_workloads.txt]. At c320, running per rank
stays <= 40 in 97% of steps [log], so rows <= 240 carry almost all replayed steps; rows 264-1536 are captured but
rarely replayed. Counts below are distinct Points (divide the run-table numbers by 4).

| contract | served rows | not served, by reason | cause |
|---|---|---|---|
| deepseek_v4_hc_boundary_norm_mxfp8 (mhc) | 18: 6-240 | inaccurate 3: rows 84, 144, 180; no_workload 30: 264-1536 | validation stored accuracy FAILED at 84/144/180 (`84:None/failed` etc.), so dispatch marks them inaccurate; >240 not in schema |
| dsv4_indexer_reindex_verify | 17: 12-240 | no_workload 30: 264-1536; out_of_contract 1 (route-level) | as designed for rows <= 240 |
| dsv4_indexer_plain_verify | 0 | no_workload 47: every row 12-1536 | scenario mismatch: D's Points carry `table_columns=16452`, the schema is `..._table_columns16388_...` [log vs schema name]; table_columns is a scenario axis (in the name), so no row can match |
| dsv4_indexer_source_verify | 0 | no_workload 47: every row | same `table_columns` 16452 vs 16388 |
| fused_moe (moe, EP4 decode) | 2: n_tokens 24, 528 | not_qualified 19: 48-960; no_workload 30: 1056-6144 | not_qualified = exactly the workloads validation measured below 1.05x (1.019-1.045, and 0.967-0.982 at 576-768) [schema]; only 24 (1.125) and 528 (1.071) pass the bar. >960 not in schema |
| mxfp8_linear (gemm) | n1792_k5120 13, n32768_k1280 17, n4608_k5120 12, n5120_k2304 21, n5120_k8192 3 | not_qualified 7 (n1792 rows 6,36,72,120,192,240; n32768 row 18); no_workload 652 | (a) 6 of D's 11 (N,K) have no schema at all: n1280_k5120, n512_k5120 (draft-like rows: multiples of 5, 5-1280), n1536_k5120 and n5120_k15360 (rows 6-294 every 6), n25600_k6144, n4096_k1280 (rows 6-1536); (b) in the 5 covered shapes, rows missing from the schema (e.g. n4608 has only 12 rows; n5120_k8192 only 132/144/156), draft rows (x5) and rows > 240 |
| dsv4_sparse_decode (smla) | 0 | 0 op dispatches at all | see section 2 |

Which layer each uncovered GEMM shape is: not determined here (the trace gives N,K,M only); an AKLR_EXPORT run plus
the call target names it (section 3).

## 2. smla: why 0 served and 0 fallback Points

- The route `sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd` is hooked and called on D: plugin
  outcomes served / out_of_contract / no_workload, each on all 4 ranks [log]. So the call site is reached; D takes the
  aiter_sparse backend with the V4 (584-byte) KV layout (the route's own 584 check passes for the served calls) [log +
  code route `dsv4_decode_route.py`; `hip_flash_mla.py:56-100` @297e54fd routes V41 layouts to compact_attention_hip
  instead].
- The op `dsv4_sparse_decode@1.0` logs NO dispatch line, so its API is never invoked [log]. In the route, the op is
  tried only via `_sparse_decode_op(...)`, which returns `FallbackReason.OUT_OF_CONTRACT` BEFORE calling the op when any
  of these fails: `q.dtype == bf16`, `q.is_contiguous()`, `extra_k_cache.dim() == 4`, `extra_k_cache.shape[2] == 1`,
  `extra_k_cache.shape[-1] == 584`, `k_cache.dtype == uint8`, `extra_k_cache.dtype == uint8`, `indices` and
  `extra_indices` contiguous [code]. That reason is swallowed (the route continues on its own path), so it is invisible
  in the trace.
- The route's own path then explains the plugin outcomes: SWA-only layers (no extra cache, <= 2 key tiles) are served
  by the single-split aiter epilogue (bitwise) = the "served" outcome; the SWA + c4 top-k layers (extra_keys 512) with
  64 heads get `_splits_topk(64, n) = None` -> `NO_WORKLOAD` (the table only has 32 and 16 heads) = the "no_workload"
  outcome [code]. So on D the PR's new op is skipped for every call, and the 64-head top-k layers run SGLang's path.
- Which guard fails: NOT determined offline (HYPOTHESIS candidates: the c4 extra cache's byte width or dtype as D's
  pool builds it, or a non-contiguous q/indices view). The V4 main pool stores uint8 [code
  `deepseek_v4_memory_pool.py:321`]; the extra (compressed) pool's layout on D was not checked.
- Also open: whether the validated schema's fixed axes (page_size 256, n_indices 128, extra_page_size 64,
  n_extra_indices 512) match D's calls; D logs "page_size to 256" [log], the rest unknown until the op is reached.

## 3. Fix plan

### 3.1 Capture D's real Points: one AKLR_EXPORT run (node)
Kit change (small): `go_cru_aklr.sh` / chain_env D env gets `AKLR_EXPORT=1 AKLR_EXPORT_DIR=/yihou/run/aklr_export`
when `EXPORT=1` (D only, arm "on", run id unused on NFS). On the node:
```bash
EXPORT=1 launch.sh <job> combined.sh <job> "ab" <new runid>        # ARMS=on: one c320 run with export on D
# then, in a container of the image with the merged checkout (no GPU needed):
python -m aklr export --from <run dir>/d0/aklr_export --to /w/results/export_<runid>
```
This writes, per scenario, kernel-less schemas listing every called Point no committed/measured file serves
(includes the 6 uncovered GEMM shapes, draft rows, indexer table_columns=16452, rows > 240, and -- once the guard is
fixed -- smla's real Points) [code `aklr/plugins/aiter/README.md` workflow]. The same run also gives a second "on"
sample. AKLR_EXPORT=1 adds a per-dispatch count; overhead on the measured window: not measured (if a clean number is
needed, the export run is a separate run from the A/B).

### 3.2 smla guard probe (in the same export run, kit-local, not for the PR)
Mount a debug copy of the route that logs the first failing guard per process (shapes, dtypes, strides of q,
k_cache, extra_k_cache, indices) once, D only. Gives the exact reason in one run. Then the smla owner fixes the
op/route (accept the real layout or reshape), re-validates.

### 3.3 Per-op fixes (owners), then re-validate + A/B
| op | fix | depends on |
|---|---|---|
| indexer plain/source | regenerate the two schemas at D's table_columns=16452 (or make table_columns any_size in the contract, a contract change for the owner); same kernels | export or the trace Points above |
| gemm | add schemas for the 6 missing (N,K) and the missing rows, incl. draft rows (x5); kernel/table per shape | export |
| mhc | fix the 3 inaccurate rows (84/144/180) or drop them | kernel owner |
| moe | kernel is 1.02-1.05x at 17 of 21 rows: below the 1.05 entry bar; needs a faster kernel (Forge round 3) or stays mostly unserved | Forge |
| smla | guard fix from 3.2 | probe |
| all | rows > 240 (captured, rarely replayed at c320): add only if the export shows them replayed | export |

### 3.4 Node time (estimate, from the v3-221 timestamps: prep+validate ~5 min, smoke ~10 min, each c320 arm ~50 min incl. start/stop)
- Export + smla probe run: ~1 h (prep 5 min + one "on" arm with export ~50 min + export step ~5 min, no GPU).
- After owners regenerate schemas/kernels (offline, no node): re-validate ~5 min, A/B off/on ~1 h 45 min, main arm
  only if needed +50 min. Total second visit ~2-2.5 h.
- Both visits: ~3-3.5 h of node time; the owner work in between is off-node.
