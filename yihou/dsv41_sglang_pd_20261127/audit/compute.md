# Audit, group "spec decode and compute flags" — SGLang PD launch for DSv4.1-Flash (2026-11-27)

Scope: read-only audit of `dsv41_vllm_pd_20261119/scripts/sgl/s3_pd_lib.sh` (pd_envs, PD_COMMON), `s3_pd_a_p4d4.sh`,
`s3_pd_onectr.sh`, `sgl_node_go2.sh`, with the current wrapper knobs (Mooncake, ionic_2, mem 0.55, P tails 2048, D tails 0, c768).
Source = SGLang 6be0d75 under `dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/srt` (abbrev. `S/`; the
`source/sglang_6be0d75` copy is partial: no environ.py, no models/). Logs: `debug/raw/openai/s3a10-p4d4-c256/p0/server.log`
(PDA_P), `debug/raw/crusoe/s2-sgl-tp4dpa4ep4-c256/` (COLO, crusoe #5034 repro).
Labels: [FH] read today (pointer), [2H] someone else's claim / my arithmetic. "measure:" = open.

Verdicts: keep / fix_now / test (needs an A/B) / discuss (user call).

## Summary table

| # | Decision | Current | Verdict |
|---|---|---|---|
| 1 | Decoder SWA bounded replay | off (auto-False on ROCm PD) | **test** (rank-1 compute lever) |
| 2 | a4w4 prefill MoE | absent (A8W4 hard-coded for V4.1) | **test** (needs a 1-line P-only overlay + accuracy check) |
| 3 | Engram host table layout | `shared` (per_node memfd), 0 % huge pages | **test** (P `per_rank` -> anon THP) after RAM check |
| 4 | `--enforce-shared-experts-fusion` | passed | keep (no-op under EP4, logged) |
| 5 | `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` | set | keep |
| 6 | DSpark block 5 + simulated AL 3.51 | set both roles | keep (benchmark contract) |
| 7 | FOOWW `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` | not set; image default True | keep (verify resolved) |
| 8 | `--fp8-gemm-backend aiter` | set | keep |
| 9 | `SGLANG_OPT_HIP_FLYDSL_MXFP8=1` | set | keep (no-op; no reader) |
| 10 | other #5034 SGLANG_* aiter/indexer/DP envs | set | keep |
| 11 | `SGLANG_DSV4_DENSE_MXSCALE` | unset (default False) | test (low priority) |
| 12 | `--cuda-graph-backend-prefill disabled` | set | keep |
| 13 | EPLB | off | test (later; measure imbalance first) |
| 14 | tokenizer workers | 2 / detok 1 (from colocated #5034) | test (cheap; measure CPU first) |

## 1. Decoder SWA bounded replay — test
- Current: not passed (`PD_BOUNDED_REPLAY=0`); resolves False: "DeepSeek-V4.1 decoder SWA bounded replay resolved to False" [FH PDA_P].
- Origin: 11-24 lib default, citing the image comment "Both PD roles run it on CUDA; PD on ROCm has not been run with it"
  [FH `S/arg_groups/deepseek_v4_hook.py` auto path, ~l.509]. The auto gate excludes ROCm PD; an explicit flag skips the
  auto path and is only checked against the decoder `incompatible` list (prefill graph not disabled/breakable; DPA unless
  attn_dp == tp and a2a none on HIP) — our shape passes it [FH same file, `if cfg.enable_decoder_swa_bounded_replay:` block].
  The "PD prefill on ROCm" / "PD decode" rejections are in the **encoder** replay list only [FH same file ~l.399-405].
- Evidence for change: llying's vLLM P runs it (default True) [FH via `research/vllm_pd_code.md:32-38`, R5 prefill.log:101];
  colocated #5034 passes it explicitly (`enable_decoder_swa_bounded_replay: True`) [FH via `research/model_structure_impl.md:39`];
  GB300 Dynamo-SGLang P and D both pass it [FH via `research/ix_sglang_dsv41.md:188,203`]; DeepSeek: "nearly halving total
  prefill computation" [2H `research/public_material.md:113`]. No PD run of ours had it on P (s3b6 was D-only, died of 209 =
  KFD issue, unrelated) [FH `debug/raw/openai/s3b6-p6d2-dci-c256/*/server.log`, `debug/pd_decode_209.md`].
- Risks: correctness untested by upstream on ROCm PD [FH hook comment]; HIP breakable prefill graph + replay crashes reported
  (#51277, #49563) [2H `public_material.md:51`] — irrelevant while prefill graph stays disabled (#12).
- Alternative / A/B: `PD_BOUNDED_REPLAY=1` (both roles), smoke output identical to colocated, then c768 FAST.
  measure: P uncached prefill tok/s per GPU and P queue at c768, replay on vs off; whether D-side flag changes anything (D
  "receives the last SWA window from prefill" [FH hook encoder list comment]).

## 2. a4w4 prefill MoE — test
- Current: V4.1 routed experts forced to MXFP8 activations: `self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"`
  [FH `S/models/deepseek_v4.py:3270-3272`] -> aiter A8W4 (`quant_dtype_a=fp8`) [FH `S/layers/moe/moe_runner/aiter.py:317-327`].
  No V4.1 a4w4 switch exists (`AITER_SITUV2_A4W4` is for SiTU-activation models) [FH `S/layers/quantization/mxfp4.py:151-161`].
- Origin: not a decision of ours; image default.
- Evidence: llying R4 a4w4 prefill MoE (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, P only): c640 463,531 -> 486,737 (+5.0 %)
  [FH numbers via `research/llying_latest.md:19,48`; single-run attribution 2H].
- Alternative: P-only overlay setting `fp8_activations=False` for the prefill role (bf16 input then takes the aiter MXFP4
  path; whether it is a4w4 per_1x32 or the smallm bf16 kernel for small M [FH aiter.py:276-285] is unverified).
  measure: kernel names in a P rocprof trace, GSM8K/needle on the P overlay, P-only tok/s A/B. This is a code port, not a flag.

## 3. Engram host table — test
- Current: `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 ... LAYOUT=shared` (deprecated env; maps to
  `EngramConfig(placement=cpu, replication=per_node, lookup=auto)` [FH PDA_P + `S/arg_groups/deepseek_v4_hook.py:79-92`]).
  Lookup resolves `auto -> all_reduce` [FH PDA_P, COLO].
- Finding [FH]: every rank, both on openai and crusoe, logs "96681 MiB resident, 0 MiB in huge pages (0%). No huge pages:
  expect ~10x slower lookups (one TLB miss per row); transparent_hugepage/shmem_enabled is 'never'" (PDA_P; COLO
  server.log 11-24 18:17). Code: `per_node` = memfd shared mapping that obeys `shmem_enabled` and is never collapsed;
  `per_rank` (replication NONE) = anonymous mmap + MADV_HUGEPAGE + MADV_COLLAPSE, obeys `transparent_hugepage/enabled`
  [FH `S/layers/engram.py:740-830`].
- Origin: copied from #5034 colocated CI env (shared). GB300 PD uses `per_rank` on P, peer shards on D [FH ix_sglang_dsv41.md:191,206];
  peer shards is CUDA-only in this image [FH hook:79-84]. llying moved Engram to HIP VMM (R10b, bundled with router backlog,
  +1.6 % for the pair) [FH llying_latest.md:20,53; split 2H].
- Alternative: P `LAYOUT=per_rank` (D stays shared). Cost: ~193 GB host RAM per rank -> ~773 GB for P + ~193 GB D [2H arithmetic].
  measure: crusoe `free -g` and `/sys/kernel/mm/transparent_hugepage/enabled` on a node; huge-page % in the P log; engram
  time in a P profile; P tok/s A/B. Also measure whether the 193 GB hipHostRegister counts against the KFD limit implicated
  in `debug/pd_decode_209.md`. The deprecated-env -> `--engram-config` rewrite is cosmetic (same resolved config [FH PDA_P]).

## 4. `--enforce-shared-experts-fusion` — keep (no-op)
- [FH PDA_P, COLO]: "Expert parallelism keeps only a slice of the routed experts on each rank, so the fused shared expert
  cannot be appended ... (only DeepEP/MegaMOE per-rank shared slots support fusion under EP)"; code returns the reason before
  checking the flag [FH `S/models/deepseek_v4.py:5025-5048`]. Shared expert runs unfused. Harmless; dropping changes nothing.

## 5. `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` — keep
- Readers exist: TP1 replicates the shared MLP [FH `S/models/deepseek_v2.py:893`]; LOCAL runs it on the local hidden
  before the DP gather, added after reduce-scatter (PoC) [FH `S/models/deepseek_common/moe_transport.py:35-43`,
  `deepseek_v2.py:1379-1381`]. From #5034. Active because fusion is off (#4). llying's shared-expert overlap (R19) result is
  not in git [FH llying_latest.md:24] -> nothing to port yet.

## 6. DSpark block 5 + simulated acceptance — keep
- `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`, `SGLANG_SIMULATE_ACC_LEN=3.51`, method `match-expected`,
  token mode `real-draft-token`, both roles. Same contract as llying (K=5, synthetic 3.51 on D) and IX rows (golden AL 3.51)
  [FH vllm_pd_code.md:119,149; ix_sglang_dsv41.md:100]. Colocated crusoe repro shows `spec_accept_rate` ~0.50 = (3.51-1)/5
  [FH COLO bench server_metrics csv; arithmetic 2H]. Changing block size with a fixed simulated AL would break comparability.
  DSpark PD validator requires static verify + mooncake/nixl/mori + DCP 1 — satisfied with Mooncake [FH hook `DSpark PD requires`].
  measure: D `sglang:spec_accept_length` in the c768 gauges (the local `results/s3g-v3215/gauges.txt` copy is empty).

## 7. FOOWW — keep (already on by image default)
- `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS = EnvBool(True)` [FH `S/environ.py:787`]; only `muse_spark_hook.py:27`
  forces it False; readers `mem_cache/unified_cache/components/swa.py`, `unified_radix_cache.py` [FH grep]. KB +5.4..+6.3 %
  was Muse colocated where the hook defaulted it off [FH KB handoff muse-fooww-prefix-reuse]. measure: confirm P uses the
  unified radix cache for DSv4.1 (if not, the env has no effect either way).

## 8-10. fp8 GEMM backend and #5034 env block — keep
- `--fp8-gemm-backend aiter`, `SGLANG_USE_AITER=1`, `SGLANG_USE_ROCM700A=0` (reader `layers/dp_attention.py:149`),
  `SGLANG_DP_USE_GATHERV=1` / `SGLANG_DP_USE_REDUCE_SCATTER=1` (readers dp_attention.py, parallel_state.py),
  `SGLANG_AITER_CAPTURE_COPY_IN=1` (parallel_state.py), `SGLANG_HIP_DSV41_INDEX_K_PAGE8=1` (memory pool; set on both roles so
  P/D layouts agree), `SGLANG_HIP_FP4_INDEXER_ROWGROUP=1` (= HIP default), `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true`
  (hip radix backend, prefill-only path), `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` [FH grep of readers in S/]. All copied from
  the 249,096 colocated config; no evidence against any of them under PD.
- `SGLANG_OPT_HIP_FLYDSL_MXFP8=1`: no reader in S/ [FH grep] -> no-op; may be dropped for hygiene, no effect.

## 11. `SGLANG_DSV4_DENSE_MXSCALE` — test, low priority
- Unset (default False) [FH via model_structure_impl.md:147]. No measurement either way. measure: dense GEMM family time in a
  P/D profile, then env A/B. Only worth it if dense GEMMs show up in the profile.

## 12. `--cuda-graph-backend-prefill disabled` — keep
- From #5034. Required for encoder replay on ROCm; decoder replay allows disabled or breakable [FH hook incompatible lists].
  HIP breakable prefill graph crashes with decoder replay are open upstream (#51277, #49563) [2H public_material.md:51].
  llying's vLLM uses `VLLM_USE_BREAKABLE_CUDAGRAPH=1` on both legs [FH crusoe vllm cmd in debug/raw/crusoe].
  Revisit only after #1 is settled.

## 13. EPLB — test (later)
- Off. GB300 decode DEP16 uses EPLB with 16 redundant experts [FH ix_sglang_dsv41.md:204]; DeepSeek guidance: prefill EPLB
  4 redundant/GPU, moe_lb 1.074 at EP4DP4 [2H public_material.md:108]. Code permits EPLB with a2a none (dispatch "dynamic")
  [FH `S/arg_groups/parallel_hook.py:785-800`]; whether the V4.1 MXFP4 aiter path accepts redundant experts is not read.
  measure: expert load histogram (`--expert-distribution-recorder-mode`) at c768 on P and D first.

## 14. Tokenizer workers — test (cheap)
- `--tokenizer-worker-num 2` (detokenizer default 1) from colocated #5034 [FH PD_COMMON, PDA_P server_args].
  Under PD both P and D front ends see each request; c768 at ISL ~127k raises tokenizer load vs c256.
  KB: TokenizerManager at 99.9 % CPU fixed by 4 workers (2H, teammate) [FH KB bottleneck-localization:73]; GLM 4/4 "no
  consistent effect" [FH KB case-crossnode-g3x1:190]; H200 blog uses 8/8 [2H public_material.md:135].
  measure: per-process CPU of TokenizerManager / detokenizer on P and D at c768; if any is >90 %, A/B 4/4.

## Out of group, noticed (one line each, not audited)
- `SGLANG_DSV4_KV_LAYOUT=v41_new` (GB300) and `--stream-interval 32` (GB300) are absent from our launch [FH ix_sglang_dsv41.md:191,201].
