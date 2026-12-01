# Kernels / communication: what vLLM P uses, what SGLang P uses, and how to port (DSv4.1-Flash P, MI355X), 2026-11-29

Category: MoE dispatch/combine collectives, decoder-tail and id gathers, RCCL settings, custom AR / quick reduce, fp8 gather,
equal-size reduce-scatter, overlap, group size. Builds on `../comm/COMM.md` (decomposition, verified K1-K8) and lenses A-E; this
file does not redo them. New first-hand work here: kernel sequence around each MoE collective in both traces
(`comm_scripts/pre_ag.py`), vLLM shared-expert stream code, aiter custom-collective size gates (vLLM image aiter 0.1.29),
cached upstream PR bodies (#51266/#51269/#51209/#53097/#43480/#44492), `language_model_only` in the v3190 log.
A draft op microbench for the tests below: `comm_scripts/comm_microbench.py` (not run).

Tags: [FH] read by me (pointer); [2H] arithmetic / inference / someone else's text. Paths: S = `debug/sglang_6be0d75/python/sglang/srt`,
V = `../dsv41_vllm_pd_20261119/source/vllm/vllm` (7a62ca0), VA = vLLM image aiter 0.1.29 at
`../dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/aiter`, PR = `debug/sglpr{,2}/<n>.json` (cached bodies;
WebSearch returned an org-policy error in this run, so PR state is as cached, not re-checked).

Standing caveat (user rule HiCache ON): the SGLang P trace (`s9-v3190-base2-c768f`) ran with `enable_hierarchical_cache: False`
[FH COMM K8; re-read via spur_remote: `p0/server.log` server_args]. Every SGLang ms below is from a HiCache-off P.

## 0. Result first

1. Both engines run the same library for the same job: **RCCL via pynccl, bf16 hidden rows, one all-gather(v) + one
   reduce-scatter(v) per MoE layer, on the compute stream, no overlap, no RCCL env tuning** [FH, sections 1-2]. Neither uses aiter
   custom AR/AG/RS or quick-reduce at P: the messages (168 MB/rank) are above every aiter custom-collective cap [FH VA, S].
   So there is **no faster vLLM comm kernel to port**; vLLM's per-call transfer (2.91-3.10 ms) and SGLang's per-call floor
   (3.12-3.33 ms) move the same bytes per link at the same ~53-57 GB/s [FH durations, 2H rate].
2. What differs, in ms per 16k step [2H on FH]: SGLang comm 181.3 vs vLLM 124.4 measured (vLLM peer at ~5k tokens), ~+45 at
   matched load (extrapolated). At measured load: ~48 ms is waiting for the slowest of 4 ranks (skew), ~9 ms is floor
   (~3 ms grouped-ncclReduce RSv vs ReduceScatter-class floor, ~2 ms extra tail/ids calls, rest unexplained).
3. Real code differences vLLM has and SGLang does not [FH]:
   (a) equal-size `reduce_scatterv` collapses to `ncclReduceScatter` (V `cuda_communicator.py:623-625`, 709-713); SGLang always
   issues 4 grouped `ncclReduce` (S `pynccl.py:261-278`);
   (b) router + top-k run on **local** rows before the gather and top-k ids/weights ride in the same gatherv
   (V `all2all.py` dispatch, trace below); SGLang gathers bf16 only and runs router + top-k + sort + fp8 quant on the 4x gathered
   rows (~0.5 ms/layer on rank 0);
   (c) a shared-expert aux stream exists (V `fused_moe/runner/shared_experts.py:74-140`) but is gated to <=256 tokens by default
   (`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`, V `envs.py:329`), so in our vLLM P trace the shared expert is serial on stream 6
   too; llying R15-R19 raise the threshold (65536) + a high-priority aux stream (`AUX_STREAM_PRIORITY=1`), R19 e2e result unknown.
   (d) group of 2 (DP2, MoE-TP2) vs group of 4 (DPA4, EP4): this is where the skew difference comes from [2H, COMM 1.3].
4. Port candidates ranked by expected ms (all [2H], none A/B'd; section 4): context-balanced DP routing (up to ~21, not a kernel),
   2x TP2 P engines (part of ~48 skew), #51269 routed-MXFP8 gather (PR measured -9.2 ms on a DEP2 16k step; up to ~30 on our TP4
   by bytes), shared expert on a high-priority side stream (~12), INT4 reduce-scatter combine (aiter #7444, lossy, not in image),
   equal-size RS (<=3), aiter custom gather for tail calls (<=2). MoRI-EP / MegaMoE: listed, user decision.

## 1. vLLM P implementation (llying R4/R5 config, our repro `pd1p1d-c640-r4-a4w4p-1124T1544`)

Config [FH `../comm/vllm_traces/prefill.cmd`]: `--tensor-parallel-size 1 --data-parallel-size 2 --moe-backend aiter
--max-num-batched-tokens 16384 --language-model-only`, env `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1
VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`. No `NCCL_*`/`RCCL_*`/`GPU_MAX_HW_QUEUES` env
(RCCL defaults) [FH same file; also llying R14 `debug/llying_fb00ff0/raw_..._prefill.cmd`]. llying tested RCCL channels/protocol:
no change [FH `debug/llying_fb00ff0/README.zh-CN.md:27`, `HANDOFF.zh-CN.md:141`].

Call chain [FH]:
- dispatch: `V/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py` prepare -> `V/distributed/device_communicators/
  all2all.py` `dispatch()` gathers `[hidden_states bf16, topk_weights, topk_ids, (+extra)]` with one `dist_group.all_gatherv(list,
  sizes)` -> `cuda_communicator.py:942` `all_gatherv` (uniform sizes -> `sizes=None`, line 954) -> `pynccl.py:347-380`
  (`ncclAllGather` uniform / grouped `ncclBroadcast` non-uniform). Row = 10,288 B (5120 bf16 + 6 fp32 + 6 int32) [FH B §2a].
- combine: `all2all.py` `combine()` -> `dist_group.reduce_scatterv` -> `cuda_communicator.py:605 _reduce_scatterv`: uniform ->
  `sizes=None` (623-625) -> aiter custom RS only if `_can_use_aiter_ag_rs` (uniform + FULL cudagraph, 883-895; never on eager P)
  -> symm-mem only if `should_nccl_symm_mem_ag_rs()` -> else `pynccl.reduce_scatter` = `ncclReduceScatter` (713, pynccl
  400); non-uniform -> `pynccl.reduce_scatterv` = grouped `ncclReduce` (pynccl 410-434).
- Kernel: `ncclDevKernel_Generic_1` only; 80 per 16k step, 40 encoder (L0-19, ~3.0 ms each) + 40 decoder-tail (piecewise graphs)
  [FH B §0].

Kernel order around one encoder MoE layer (vLLM dp1, a 16k step) [FH `comm_scripts/pre_ag.py` on
`vllm_traces/dp1_*.trace.json.gz`; all on stream 6]:
`... mega_mhc_kernel 0.41-0.45 -> router Cijk (local rows) 0.074-0.081 -> shared expert flydsl mxfp8 k5120 0.33-0.37 +
_silu_and_mul_mxfp8 0.04 + k2304 0.17-0.20 -> topkGatingSoftplusSqrt 0.054-0.060 -> **AG 2.97-2.99** -> moe sorting (P23 0.045)
-> dynamic_per_group_scaled_quant fp4 0.060 -> gemm1_a4w4 0.80 -> gemm2_a4w4 1.03-1.06 -> **RS 2.98-3.01**`.

Times [FH COMM 1.2 / K3, 13 rank-steps with 16k own tokens]: comm 118.4-135.7, mean 124.4 ms/step; sum of per-call min over the
2 ranks 117.6-125.8 (mean 122.0); RS skew 14-82 us. Matched to 16k+16k: comm ~137 [2H linear extrapolation, +1.08 ms per 1k peer
tokens, outside measured range]. The peer rank (fewer tokens) absorbs the wait (its AG calls 5.6-12 ms) [FH B §0].

Other vLLM facts relevant to porting [FH]:
- aiter custom AG in VA: `should_custom_ag` caps per-rank input at `AITER_CUSTOM_AG_MAX_SIZE`, default max_size/(2*world) = 128 MiB
  at world 4 (VA `dist/device_communicators/custom_all_reduce.py:283-288, 2222-2236`); custom RS default cap 64 MiB (`:289, 2407-2425`);
  `custom_all_gatherv` returns None above `_ALL_GATHERV_BYTES_PER_RANK*world` because "NCCL is the faster" (`:2604-2640`). Our
  per-rank 16,384x5120 bf16 = 160 MiB is above all of them [2H arithmetic].
- DBO off in llying's command; llying records DBO as rejected by vLLM for Engram models [FH README:27].

## 2. SGLang P implementation (image 6be0d75, run `s9-v3190-base2-c768f`, TP4 + DPA4 + EP4)

Config [FH `p0/server.log` server_args via spur_remote, and `scripts/sgl/s3_pd_lib.sh:94-98,167`]: `moe_a2a_backend 'none'`,
`ep_size 4`, `language_model_only False` (settles COMM open question 9), `enable_decoder_swa_bounded_replay`, env
`SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
ROCM_QUICK_REDUCE_QUANTIZATION=INT8 GPU_MAX_HW_QUEUES=5`; no `NCCL_*` env (only `NCCL_DEBUG` when `PD_NCCL_DEBUG` set, line 104).
`SGLANG_ENABLE_DP_GATHER_FP8` unset (default off).

Call chain [FH, re-read this run]:
- dispatch: `S/models/deepseek_common/moe_transport.py:174-187` (shared expert on local rows at 179-180, then `_mask_dp_pad_rows`,
  then `dp_gather_replicate`) -> `S/layers/dp_attention.py` `_dp_gather_via_all_gatherv` -> `S/distributed/parallel_state.py:1465-1495`
  `all_gatherv` (equal sizes -> `sizes=None`) -> `pynccl.py:199-241` `ncclAllGather`. bf16 hidden only.
- combine: `moe_transport.py:257-267` -> `parallel_state.py:1281-1311` `reduce_scatterv` (**no equal-size collapse**) ->
  `pynccl.py:243-279`: `ncclGroupStart` + 4 x `ncclReduce(root=r)` + `ncclGroupEnd`. Same code on upstream main as of the local
  clone's newest ref (2026-11-20) [FH `git show origin/main:.../pynccl.py`, `parallel_state.py`].
- Kernel: `ncclDevKernel_Generic_1` only, 82/step, single stream (s6), ~0 overlap [FH COMM K1].

Kernel order around one encoder MoE layer (rank 0, middle steady step) [FH `comm_scripts/pre_ag.py` on
`traces_v3190/*TP-0*`]:
`... flydsl k8192 0.47 -> hc_boundary_prefill 0.57-0.59 -> _rmsnorm_sinkhorn 0.20-0.21 -> shared expert flydsl mxfp8 k5120
0.31-0.32 + _silu_and_mul_clamp 0.08 + k2304 0.16-0.17 -> pad-mask elementwise ~0.08 -> **AG 3.20-3.32 (8.14 at L2)** ->
router Cijk (gathered 4x rows) 0.215 -> topk_gating 0.076 -> moe sorting (P23 0.18) -> dynamic_per_group_scaled_quant fp8 0.205
-> moe1 a8w4 2.3-2.8 -> quant 0.44 -> moe2 1.6-1.9 -> **RS 3.2-4.5**`.
So SGLang does on gathered rows what vLLM does on local rows (router GEMM, top-k): ~0.29 ms vs ~0.13 ms per layer; MoE quant/sort
differences belong to the MoE lens [FH durations, 2H attribution].

Times per 16k step, mean over 4 ranks steps 2-6 [FH COMM 1.1]: AG 86.3, RSv 92.0, tail AG+RSv 2.6, ids 0.3, total 181.3; floor
(sum of per-call min over ranks) 130.6; skew 50.7 (AG 23.5 of which 20.8 at L2/L8/L14; RSv 26.3).

## 3. Gap per 16k step

| line | vLLM | SGLang | gap | how matched |
|---|---|---|---|---|
| measured | 124.4 (full rank, peer ~5k tok) | 181.3 (4-rank mean) | +56.9 | not matched: vLLM peer partial [FH] |
| matched-load estimate | ~137 | 181.3 | ~+45 | vLLM linear fit +1.08 ms / 1k peer tokens extrapolated to 16k peer [2H, COMM 2] |
| floor (per-call min) | 122.0 | 130.6 | ~+9 | min over ranks in both [FH sums, 2H difference] |
| skew (mean - min) | ~2.4 | 50.7 | ~+48 | at measured load [2H on FH] |

The skew and the indexer bucket are coupled (per-rank comm + indexer ~constant 201.7-209.7 ms) [FH COMM K5]; removing skew only
pays if the slow rank's compute also shrinks or equalises [2H].

## 4. Port options into SGLang

Common test protocol for every option: (i) op microbench at the 16k shape (`comm_scripts/comm_microbench.py` or the PR's own test),
inside the SGLang image, 4 GPUs of one node, record `NCCL_DEBUG=INFO` (RCCL version/algo is not known for the image); (ii) single-node
e2e A/B on the same node, P with **HiCache ON**, Mooncake KV, c768 (tune point per memory), primary metric P per-token computed
prefill rate from step logs + one P profile (re-run `../comm/scripts/a_align.py`, `../comm/B_scripts/buckets.py`), e2e tok/s/GPU as
confirmation. Perf-phase rule: no accuracy gate unless the user asks; lossy options are flagged.

### P1. Context-balanced DP rank assignment (not a kernel port; listed because it is the largest comm item)
- How: change how the router / bootstrap room picks the P DP rank (`follow_bootstrap_room`, COMM A §5) so per-rank context
  (c_sk 22k-401k in the trace) is levelled; or cap per-rank context skew in the scheduler.
- Availability: config/router code, no aiter. Expected: up to ~21 ms (AG mean-min at L2/8/14) [2H, mechanism unproven].
- Effort medium; risk: prefix-cache locality (HiCache hits are per rank) may drop -> more compute. Test: first measure per-rank
  c_sk vs L2/8/14 AG skew over >=50 steps (HiCache on), then a dispatch A/B.

### P2. Equal-size `reduce_scatterv` -> `ncclReduceScatter` (vLLM behaviour)
- How: in `S/distributed/parallel_state.py:1292-1309` after computing `chunk_size`, `if sizes is not None and all(s == sizes[0]
  for s in sizes): sizes = None` before `pynccl_comm.reduce_scatter(...)` (mirror of V `cuda_communicator.py:623-625`). Unequal
  partial chunks keep the grouped path. ~3 lines; no upstream PR found in the cached list (search the live PR list to confirm).
- Availability: patch only. Expected <= ~3 ms (RSv floor 65.7 vs AG floor 62.8) [2H]; whether ncclReduceScatter is faster than 4
  grouped ncclReduce on RCCL at 671 MB / 4 ranks is unmeasured.
- Risk low (same sum; reduction order may differ -> bitwise differences only). Bounded replay: tail rows are unequal-or-small; no
  effect. Test: microbench `rs_bf16` vs `rs_grouped`; go to e2e only if >= ~0.1 ms/call.

### P3. Route + MXFP8-quantise local rows, gather fp8 rows + e8m0 scales + top-k (open sglang #51269, stacked on #51266)
- What it is [FH PR 51269 body]: `SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL` (gatherv path) — each rank routes its own rows and
  quantises to MXFP8; one grouped all_gatherv carries fp8 rows + scales + top-k ids/weights (5.3 KB vs 10 KB a row); aiter fused_moe
  takes the pre-quantised input. Needs shared expert on local rows + aiter MoE runner (both true in our P). aiter deps
  (`dynamic_per_group_scaled_quant` group 32 e8m0, `per_1x32_mx_quant_hip`, `all_gather_reg`, MXFP8 passthrough) are stated to be in
  pins 285579b62 and 581579ab5; our image's aiter is 285579b62 [FH `research/aiter_moe_tuning.md:3`] -> no aiter bump [2H on PR text].
- PR numbers: DEP2 2x MI355X 16k prefill step 375.0 -> 365.8 ms; agentic c256 +4.5% / +1.3% (GPUs swapped); GSM8K 0.903 [FH body].
- How: cherry-pick #51266 + #51269 onto 6be0d75 (diff not cached locally; fetch with gh outside this workflow). Touches
  `moe_transport.py` / `dp_attention.py` / aiter MoE runner / `environ.py` [2H from body]. It also gives SGLang vLLM's
  route-before-gather order (section 2) and removes the gathered-row router + fp8 quant.
- Expected [2H]: bytes -> 0.53x, AG floor 62.8 -> ~33 => up to ~30 ms, plus ~0.35 ms/layer x 20 ~ 7 ms compute, minus local quant.
  The PR's measured -9.2 ms on DEP2 is far below the byte arithmetic for that shape too (~28 ms), so expect the PR number's order
  until our microbench says otherwise. Note: this goes below vLLM's floor (vLLM gathers bf16).
- Interaction with our MoE lens: #51269 feeds MXFP8 (a8w4) to fused_moe; if the MoE lens moves P to a4w4 (vLLM's choice), the
  gathered fp8 rows would be re-quantised to fp4 or the gather should carry fp4 — needs a design choice. With
  `SGLANG_ENABLE_DP_GATHER_FP8=1` instead (in image, default off), HIP crashes in `per_token_group_quant` (code read, PR #51209
  fix +12 lines, open) and the payload is dequantised to bf16 then re-quantised (double rounding) [FH PR 51209 body, COMM K7].
- Risk: lossy (router sees bf16 local rows, fine; experts see MXFP8 = what fused_moe does anyway, so likely numerically ~same as
  today's a8w4 path [2H]); bounded replay: the PR's skip decision uses rank-uniform state only [FH body]; HiCache: none.
- Test: microbench `ag_mxfp8` vs `ag_bf16`; then e2e A/B env on/off.

### P4. Shared expert on a high-priority side stream, overlapped with the gather (llying R15-R19 analogue)
- SGLang today: `moe_transport.py:179-180` runs `moe._forward_shared_experts(local_hidden_states)` serially before
  `dp_gather_replicate` [FH]; per layer ~0.57-0.59 ms (k5120 + silu + k2304) [FH pre_ag.py] -> ~11.5 ms/step over 20 encoder layers.
- How: create one `torch.cuda.Stream(priority=-1)` per device (module-level); before the gather: `side.wait_stream(cur)`; run the
  shared expert under `torch.cuda.stream(side)`; record an event; launch the gather on the current stream; before the add at
  `moe_transport.py:279-281` wait on the event; `record_stream` the shared output. Only for eager extend (graph capture path
  unchanged). vLLM's version: `maybe_execute_in_parallel` + `aux_stream()` (V `models/deepseek_v4/amd/model.py:795-889`,
  `utils/torch_utils.py:850-859`), threshold env `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`.
- Evidence [FH llying `EXPERIMENT.zh-CN.md:609-637`]: 2-GPU microbench AG 3.071 ms, shared GEMMs 0.621, overlapped 3.075; in the engine
  the aux stream landed on the same HW queue as the main stream (HIP maps streams round-robin to `GPU_MAX_HW_QUEUES`) until a
  high-priority stream was used (74% of moved GEMM time overlapped RCCL). End-to-end R17-B lost, R19 result not in git
  (branch head fb00ff0) [FH].
- SGLang specifics: P runs `GPU_MAX_HW_QUEUES=5` (vLLM default 4) [FH s3_pd_lib.sh:97] — queue mapping differs, so verify the
  side-stream kernels land on another queue in the profile. 4-rank AG (3 links) may use more RCCL CUs than llying's 2-rank test
  [2H]. Expected ~11 ms [2H]. Effort small (~20 lines). Risk: stream-ordering bugs (use events, not syncs); DSpark aux capture
  unaffected (shared expert output only); bounded replay tail rows tiny -> skip below a row threshold. Test: microbench
  `ag+shexp_prio-1` vs `prio0` vs serial on 4 GPUs; then e2e with a profile showing the GEMMs on a different queue.

### P5. Smaller MoE group: two TP2/DPA2 P engines per 4 GPUs (vLLM-like), EP2 or MoE-TP2 (`--ep-size 1`)
- How: config only (`--tp 2 --dp 2 --enable-dp-attention`, `--ep-size 2` or `1`); with `--ep-size 1` the gatherv/reduce_scatterv
  path still applies (`_use_reduce_scatterv` needs only gatherv active, `moe_transport.py:133-138`; `should_use_dp_reduce_scatterv`
  would be False, `layers/moe/utils.py:821-840`) [FH]. MoE-TP2 gives every rank half of every expert = vLLM's routed shape
  (vLLM kernel `gemm1_a4w4_port_..._i1152`) [FH trace]; whether SGLang's aiter has tuned a8w4/a4w4 rows at inter 1152 / E 384:
  unknown (MoE lens).
- Expected: removes max-of-4 -> max-of-2 and (MoE-TP) the EP load skew; part of ~48 ms; per-call floor unchanged on a full mesh
  [2H]. Two P engines also double scheduler / Mooncake endpoints (KV transfer engine stays Mooncake).
- Risk: per-GPU expert weights double vs EP4 -> less HBM for device KV/HiCache; vLLM P holds the same half-of-experts per GPU and
  still had 38.4M KV tokens/rank at GMU 0.95 [FH llying_latest.md §2] — suggestive, not a SGLang measurement. HiCache must stay on:
  check the boot memory log first. Test: 1-node shape A/B at c768, HiCache on.

### P6. Quantised combine: INT4 reduce-scatter (aiter PR #7444), or QuickReduce
- What exists: #53097 (open, token-parallel prefill for pure TP on gfx950) side-loads ROCm/aiter#7444 (open) "INT4 reduce-scatter"
  and uses it for the `wo_b` and MoE-output reduce-scatters; it reports 26 ms saved vs INT4 all-reduce on a 64K request, GSM8K
  unchanged [FH PR 53097 body]. QuickReduce (INT8/6/4 all-reduce) is in the image but not wired to the DP combine (COMM D A3).
- How for our DPA path: replace `pynccl_comm.reduce_scatter` in `reduce_scatterv` (equal sizes) with the #7444 op when rows >=
  threshold; needs #7444 side-loaded (not in our aiter 285579b62 [2H: PR open]).
- Expected: combine bytes ~0.25-0.3x (INT4 + scales) -> up to ~45 ms of the 65.7 RSv floor, minus quant/dequant [2H]; skew
  unchanged. Risk: lossy on summed expert outputs (feeds the residual); custom kernel at 671 MB/4 ranks untested; HBM workspace vs
  HiCache. Test: microbench the #7444 op at 4 x 16384 x 5120 vs `rs_bf16`; numerics vs bf16 on real MoE outputs; then e2e.
  Status: needs aiter source bump -> flag to the user.

### P7. aiter custom gather for the decoder-tail / ids calls
- 42 small calls cost 2.9 ms/step (latency-bound, 0.04-0.28 ms) [FH COMM 1.1]. `all_gatherv` always uses pynccl (S
  `parallel_state.py:1477`); aiter `custom_all_gatherv` (multi-tensor, one launch) exists in VA; presence in 285579b62: not checked
  (#51266 says `all_gather_reg` is in that pin [FH body]). Expected <= ~2 ms [2H]. Effort small-medium. Test: profile tail calls.

### P8 (user decision). MoE all-to-all: MoRI-EP (`--moe-a2a-backend mori`) / MegaMoE (aiter MegaMoEv2)
- Separate component from KV transfer; needs the user's decision. Gates in our image [FH COMM K6]: HIP + DPA requires
  `moe_a2a_backend none` when bounded replay is on (S `arg_groups/deepseek_v4_hook.py:478-500`); V4.1 with vision layers and
  `language_model_only False` (confirmed in the v3190 log, this file) allows only none/CUDA MegaMoE (S `models/deepseek_v4.py:4834-4850`)
  -> would need `--language-model-only` (vLLM P runs it). Chunk 16k needs `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK>=16384`.
  MoRI EPv2 AsyncLL for TBO: open #44492 [FH body]. llying measured EP2 + MegaMoE on vLLM P: full step +35% [FH README:27].
  Expected bytes ~0.82x bf16 (uniform routing) [2H]. Not recommended to start without the user.

### Not applicable at P (unchanged from COMM 3a) [FH/2H]
aiter custom AR / fused AR+RMSNorm / QuickReduce all-reduce (no all-reduce at P under attn_tp=1); torch symm-mem (CUDA table);
MSCCL++ (bypassed by gatherv); RCCL channel/protocol env (llying: no change on vLLM; floor ~ link rate); SGLang TBO (asserted off
for V4.1 hc_pre_from_prev); #43480 mori-cco wo_b GEMM+AR fusion (needs attn TP>1; its fp8 gather half is the accuracy-costly part
[FH body]).

## 5. Open questions (measurement that settles each)
1. HiCache-on SGLang P profile (same capture recipe) before any decision; how comm/skew move with HiCache on is unknown.
2. RCCL version and algorithm in the SGLang image; ncclReduceScatter vs grouped ncclReduce at 671 MB / 4 ranks (P2) — run
   `comm_microbench.py` with `NCCL_DEBUG=INFO`.
3. Why #51269's measured -9.2 ms/step (DEP2) is ~1/3 of the byte arithmetic: microbench `ag_mxfp8`, then a profile of the PR branch.
4. Whether the shared-expert side stream hides fully under a 4-rank AG with `GPU_MAX_HW_QUEUES=5`: microbench + engine profile (P4).
   Also read llying's R19 result when pushed.
5. a8w4 vs a4w4 choice (MoE lens) decides whether the gathered payload should be MXFP8 (#51269) or fp4.
6. Per-rank context vs L2/8/14 skew mechanism (P1) and per-layer expert counts (`--expert-distribution-recorder-mode`) for the RSv
   skew (P5 MoE-TP vs EP).
7. Device memory left for KV + HiCache with TP2/DPA2 engines (P5): boot log of a DPA2 P with HiCache on.
8. Live state of #51209/#51266/#51269/#53097/aiter #7444 (cached bodies only; WebSearch blocked by org policy here).
9. Presence of `custom_all_gatherv` / #7444 ops in the SGLang image's aiter 285579b62 (python import in the image).
