# Lens A - SGLang P communication decomposition (DSv4.1-Flash, MI355X, PD prefill), 2026-11-29

Source: torch traces `research/why_half/traces_v3190/*TP-{0..3}*` (run s9-v3190-base2-c768f, P TP4 + DPA4 + EP4, 8 steps
`step[EXTEND toks=16384]` per rank). Scripts (this dir): `scripts/a_align.py` (per-call table, cross-rank alignment),
`scripts/a_segments.py` (per-rank compute between collectives), `scripts/a_overlap.py` (comm/compute overlap). Raw outputs:
`a_align.out`, `a_segments.out`, `a_overlap.out`. Tags: [FH] read in trace/code/config (pointer given), [2H] arithmetic or
inference. S = `debug/sglang_6be0d75/python/sglang/srt`.

## 0. Headline
- Comm = 82 `ncclDevKernel_Generic_1` per step, 100% RCCL, ~0 overlap with compute (0.02-0.34 ms/step of other kernels run
  concurrently) [FH a_overlap.out]. Mean over ranks 181 ms/step in aligned steady steps 2-6 (rank 1: 164, rank 3: 205) [FH a_align.out].
- 98% of it is 40 calls: per encoder layer L0-19 one MoE all-gather (AG) + one MoE reduce-scatterv (RSv) of bf16 hidden
  [FH trace order + code, section 2]. Decoder layers L20-39 (bounded replay tail rows) add 40 tiny calls, 2.7 ms total.
- Split of the 181 ms [FH a_align.out TOTAL line]: **transfer floor (sum over calls of min-over-ranks duration) 130.6 ms**;
  **skew wait (mean-over-ranks minus min) 50.7 ms**. Per-call max-over-ranks sum 230 ms.
- The floor runs at ~51-54 GB/s per peer link per direction (section 3), the same rate llying measured on one MI355X xGMI link
  with rccl-bench (53.9/52.9 GB/s) [2H: llying's number, `research/llying_latest.md:103-104`].
- Skew has two separate sources [FH a_segments.out]: (a) attention-side, almost all at the 3 KV-source layers L2/L8/L14
  (~15 ms max-min each), ordered by per-rank context length; (b) MoE-side, spread over all 20 layers (per-layer max-min sum
  47.5 ms) while per-rank MoE totals are nearly equal (105.6-111.6 ms) - i.e. per-layer imbalance that averages out over layers
  but is paid at every RSv.

## 1. What the 82 calls are (order within the step, rank 0, step 3) [FH a_align.out + trace kernels around each call]
| idx | kind | n | issuing code | neighbours in trace | grid |
|---|---|---|---|---|---|
| 0 | input-ids gather (pre-forward) | 1 | `dp_gather_replicate(input_ids_global, input_ids[:,None].clone())` S/models/deepseek_v4.py:4592-4606 | prev Memcpy DtoD + CPU `aten::clone`; at step start (+3.4 ms) | 32 |
| 1,3,..,39 | encoder MoE AG | 20 | `MoeRowTransport.__init__`: `_mask_dp_pad_rows` (masked_fill_) then `dp_gather_replicate(global_buf, local)` S/models/deepseek_common/moe_transport.py:174-187, 66-74 | prev elementwise from CPU `aten::masked_fill_`; next `Cijk_...` router GEMM | 48 |
| 2,4,..,40 | encoder MoE RSv | 20 | `return_output`: `tp_group.reduce_scatterv(global, output=local, sizes=get_dp_global_num_tokens())` S/models/deepseek_common/moe_transport.py:257-267 | prev `mfma_moe2_afp8_wfp4_bf16_*` (routed expert down GEMM) | 48 |
| 41 | tail input-ids gather | 1 | `_gather_late_layer_ids` -> `dp_gather_replicate(...clone())` S/models/deepseek_v4.py:3636-3641 | prev Memcpy DtoD + `aten::clone`; next `_hc_boundary_partial_kernel` (layer-20 boundary) at +499 ms | 1 |
| 42,44,..,80 | decoder MoE AG (tail rows) | 20 | same as 1 | next `hgemm_bf16_t32x96x64x4` (small-M GEMM) | 46 |
| 43,45,..,81 | decoder MoE RSv (tail rows) | 20 | same as 2 | prev `gemm2_a4w4_port_*` (small-M MoE) | 46 |

- No CPU op encloses the launches: they are `hipModuleLaunchKernel` directly under `step[...]` (pynccl via ctypes, not c10d)
  [FH trace: 656/656 nccl launches have no enclosing cpu_op]. Attribution therefore uses order + neighbouring kernels + the CPU
  ops that end just before each launch, matched to code.
- Encoder/decoder split matches the config: 40 layers, `kv_source_layer_ids [2,8,14,20]`, `candidate_source_layer_id 20`
  [FH /scratch/models/DeepSeek-V4.1-Flash-1017/config.json text_config] and bounded replay ON (`enable_decoder_swa_bounded_replay: True`
  [FH p0/server.log server_args]). No Engram, lm_head, mHC or shared-expert collectives appear in the 82 [FH count 1+40+1+40].
  Shared expert runs locally before the gather (`SGLANG_DP_SHARED_EXPERT_LOCAL=1`, moe_transport.py:160,180-181) [FH].

### Which RCCL primitive each call is [FH code path]
- Prefill extend steps select `DpPaddingMode.SUM_LEN` (S/layers/dp_attention.py:188-193), so with `SGLANG_DP_USE_GATHERV=1`
  (set in the run's `s3_pd_lib.sh` [FH runs/s9-v3190-base2-c768f/s3_pd_lib.sh]) the gather goes
  `_dp_gather` -> `_dp_gather_via_all_gatherv` (dp_attention.py:1011-1032, 928-967) -> `tp_group.all_gatherv`
  (S/distributed/parallel_state.py:1465-1525). All 4 ranks had 16,384 rows, sizes are equal, so `sizes=None` and
  **AG = one `ncclAllGather`** (parallel_state.py:1489-1490; pynccl.py:233-241).
- fp8 gather is off: `SGLANG_ENABLE_DP_GATHER_FP8` default False (S/environ.py:1088) and not set; trace shows 1 gather call per
  layer, not 2 (payload + scales) [FH].
- **RSv = `ncclGroupStart` + 4 x `ncclReduce` (one per root) + `ncclGroupEnd`**: `reduce_scatterv` passes `sizes` through
  unchanged (parallel_state.py:1281-1310) and pynccl uses grouped `ncclReduce` whenever `sizes is not None`
  (pynccl.py:261-278) - unlike all_gatherv it does not collapse equal sizes to `ncclReduceScatter` [FH].
- The aiter custom AG/RS (IPC symmetric buffers, `SGLANG_USE_AITER_AG`, `SGLANG_DP_USE_REDUCE_SCATTER`) is not on this path:
  the gatherv/reduce_scatterv branch calls pynccl directly, and aiter's `should_custom_ag/ar` bounds message size anyway
  (parallel_state.py:1187-1205, 1313-1325) [FH]. Server log: `[AR] Using AiterCustomAllreduce (AMD default)` - used for
  all-reduce only; no all-reduce occurs in this step [FH].

## 2. Bytes per call [hidden 5120, buffer dtype = model dtype bf16: S/layers/dp_attention.py:487-496; config dtype bfloat16]
| kind | per-rank send | per-rank receive | message |
|---|---|---|---|
| encoder AG | 16,384 x 5,120 x 2 B = 167.8 MB (to each of 3 peers, ring/mesh) | 3 x 167.8 = 503 MB | out 671 MB [2H] |
| encoder RSv | in 671 MB bf16, out 167.8 MB; each rank's 167.8 MB row block reduced at its root | ~503 MB | [2H] |
| input-ids gathers | 16,384 x 8 B = 131 kB (if int64; dtype not checked) | | [2H] |
| decoder AG/RSv | tail rows only; row count not recorded in trace (L3: DSpark tail <=128 rows/request) | | unknown, latency-bound 0.04-0.10 ms [FH durations] |
Note: the per-rank message 167.8 MB equals llying's "168 MB AG/RS" message on vLLM P (16,384 tokens x 5,120 x 2 B) [2H match].

## 3. Per collective type, aligned steady steps 2-6 (ms per step) [FH a_align.out]
Steps aligned by absolute time (rank 3's profile window starts one step earlier); after alignment collective END times agree
across ranks to 0.001-0.07 ms per call, so durations are comparable across ranks and min-over-ranks ~= transfer [FH].
| kind | n/step | mean dur | sum mean-over-ranks | sum of min (transfer) | skew mean-min | skew max-min | per-rank sum r0/r1/r2/r3 |
|---|---|---|---|---|---|---|---|
| encoder AG | 20 | 4.32 | 86.3 | 62.8 | 23.5 | 49.5 | 82.2 / 65.5 / 87.3 / 110.3 |
| encoder RSv | 20 | 4.60 | 92.0 | 65.7 | 26.3 | 48.1 | 90.9 / 95.3 / 89.1 / 92.6 |
| decoder AG | 20 | 0.05 | 1.0 | 0.8 | 0.2 | 0.4 | |
| decoder RSv | 20 | 0.08 | 1.6 | 1.2 | 0.4 | 0.8 | |
| ids gathers | 2 | 0.29 / 0.04 | 0.33 | 0.03 | 0.3 | | |
| **total** | 82 | | **181.3** | **130.6** | **50.7** | | 175-176 / 164 / 179-181 / 205-208 per step |

- Transfer per encoder call: AG min 3.12-3.17 ms, RSv min 3.20-3.33 ms, flat across layers [FH per-call table].
  Effective rate [2H]: 167.8 MB per peer link / 3.13 ms = 53.6 GB/s per link per direction (AG; NCCL busbw 503 MB/3.13 ms =
  161 GB/s); RSv 167.8/3.29 = 51 GB/s. llying's rccl-bench on one MI355X xGMI link: 53.9/52.9 GB/s per direction [2H].
  Assumption [2H]: GPUs 0-3 are pairwise directly linked (each rank uses 3 links); topology not read in this lens.
- RSv (grouped ncclReduce) is ~5% slower than AG at the floor (3.29 vs 3.13 ms). Whether `ncclReduceScatter` would be faster is
  not measured: A/B = force `sizes=None` in `reduce_scatterv` when all sizes are equal.

## 4. Where the skew comes from [FH a_segments.out]
Collective ends are synchronised, so per-rank time from one collective's end to the next one's start is that rank's compute.
- `attn` segment (prev RSv end -> AG start: attention, indexer, mHC, local shared expert, quant): equal across ranks (max-min
  0.15-0.42 ms) on 17 of 19 layers; at **L2, L8, L14 (the KV-source layers) max-min = 15.0 / 14.8 / 14.6 ms**, rank order
  r1 > r0 > r2 > r3 every time (L2: 26.6 / 21.4 / 18.7 / 11.6 ms). Per-rank context in the step label: r1 c_sk 335-400k,
  r0 230-296k, r2 169-235k, r3 ~22k (+ a bs=2 step) [FH step names]. Order matches context [FH]; causality (KV-source work
  scales with context) is [2H].
  The AG's skew (23.5 ms mean-min) is mostly these 3 calls: calls 5/17/29 mean-min 7.0 + 7.0 + 6.8 = 20.8 ms [FH per-call table].
- `moe` segment (AG end -> RSv start: router GEMM, top-k, routed experts): per-rank totals 109.4 / 105.6 / 111.6 / 108.3 ms,
  but per-layer max-min 0.5-4.3 ms, sum 47.5 ms; the slowest rank changes from layer to layer [FH]. Consistent with EP4
  expert-load imbalance (each rank owns 96 experts) [2H]; per-rank routed-token counts per layer were not recorded - the
  measurement is the SGLang expert distribution recorder (`expert_distribution_recorder_mode`, off in this run [FH server_args]).
- Step 1 (800 ms) on ranks 0-2 carried 455-471 ms of comm while rank 3 carried 163 ms: rank 3 was the slow rank for ~300 ms in
  that step (its label: bs=2, c_sk 630k) [FH a_align.out whole-step table]. Excluded from steady stats.

## 5. Candidate levers by component (code facts; no effect measured here)
| component (ms/step) | lever | evidence / status |
|---|---|---|
| AG transfer (62.8) | fp8 wire format for the gather: `SGLANG_ENABLE_DP_GATHER_FP8=1` (dp_attention.py:855-890) | exists in this tree, default off, "accuracy-gated"; bytes per token 10,240 -> 5,120 + 160 (scales) [2H]; adds quant + dequant kernels; untested |
| RSv transfer (65.7) | bf16 required for NCCL SUM (environ.py:1081-1087 comment); `ncclReduceScatter` instead of grouped `ncclReduce` | A/B not run |
| AG+RSv transfer | EP all-to-all dispatch/combine (moe_a2a_backend mori / deepep-class) instead of AG/RSv | uniform-routing estimate [2H]: each of the 3 remote ranks owns none of a token's 6 experts with prob (3/4)^6 = 0.178, so a token goes to 3 x 0.822 = 2.47 remote ranks vs 3 for AG -> ~18% fewer bytes, before routing skew; separate component from the KV-transfer engine (Mooncake stays) - **user decides** |
| all comm (181) | overlap: two-batch overlap (`enable_two_batch_overlap` False in run; async gather/RSv code at dp_attention.py:1192-1240, moe_transport.py:301-460) | comm currently 0% overlapped [FH]; not tested on this model/path |
| attn skew (~44 at L2/8/14) | balance per-rank context (router `follow_bootstrap_room` decides the rank) | measurement: per-rank c_sk vs L2/8/14 segment time over more steps |
| MoE skew (47.5 max-min) | EPLB (`enable_eplb` False), redundant experts, or MoE-TP like vLLM (no expert ownership) | needs per-rank expert token counts first |
| link rate | RCCL tuning (channels etc.) | floor already equals llying's single-link rccl-bench rate [2H]; no evidence of headroom |

## 6. Relation to vLLM (pointers for the other lenses; all [2H])
- vLLM P comm 124 ms/step (L6 section 3a). 20 encoder layers x (3.1 + 3.1) ms at 168 MB per link per collective = ~124 ms, i.e.
  vLLM's comm is approximately the same transfer floor as SGLang's 128.6 ms encoder floor. If that holds, SGLang's extra comm
  (~+52-57 ms) is approximately its skew wait (50.7 ms), not more bytes or slower links. Not settled: needs per-call min over
  vLLM's 2 ranks (vLLM's own skew share) and confirmation that vLLM also runs only 20 full layers per chunk.
- Group size: 4 ranks over 3 links vs 2 ranks over 1 link carry the same 168 MB per link per collective for the same 16,384
  own tokens, so per-layer transfer time is the same in both engines [2H]; the group size changes skew exposure (max over 4 vs 2).

## 7. Caveats
- One capture, 5 steady steps, during client warmup (P waiting ~30); context per rank 22k-400k. Skew depends on the request mix.
- The profiled run had `enable_hierarchical_cache: False` [FH p0/server.log]. The user requires HiCache ON for SGLang; this
  decomposition should be re-captured on a HiCache-on run before using it for decisions.
- Server args print `dp_size: 1, attn_dp_size: 4` (DPA via `--enable-dp-attention`) [FH].
