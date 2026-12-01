# Lens D - aiter / ROCm / RCCL alternatives for SGLang P communication (DSv4.1-Flash, MI355X), 2026-11-29

Tags: [FH] = I read the code line / trace / document at the pointer; [2H] = arithmetic, inference, or someone else's text.
Paths: `S` = `debug/sglang_6be0d75/python/sglang/srt` (image sglang 6be0d75), `V` = `../dsv41_vllm_pd_20261119/source/vllm` (7a62ca0),
`T` = `research/why_half/traces_v3190` (SGLang P, 4 ranks), `VT` = `research/why_half/comm/vllm_traces` (vLLM P, 2 ranks).
Scripts written for this lens: `research/why_half/comm/D_scripts/` (nccl_calls*.py, nccl_floor2.py, moe_skew.py).

**Limitation: the WebSearch tool returned an org-policy error on every call (4/4, 2026-11-29).** Published numbers below come
only from sources already cached in the workspace (sglang PR bodies in `debug/sglpr*/`, blogs in `debug/web/`,
`research/public_material.md`, llying's `debug/llying_fb00ff0/EXPERIMENT.zh-CN.md`). Anything about public ROCm/RCCL/aiter
blogs (QuickReduce, MSCCL++, MoRI-EP microbenchmarks, DeepEP ROCm ports) is **not verified here** and is listed as an open item.
aiter source is not in the workspace; aiter availability is inferred from the sglang call sites only.

User constraints carried: HiCache stays ON for SGLang (user, 2026-11-29); KV transfer stays Mooncake; MoE all-to-all libraries
(MoRI-EP, DeepEP, MegaMoE) are a separate component and need the user's decision.

---

## 0. Result first

1. **What the P comm is** [FH]: per 16k-token step, 82 RCCL calls = 40 large (>1 ms) + 42 small (2.9 ms total). The 40 large
   ones are the per-MoE-layer DP gather (`all_gatherv`) and combine (`reduce_scatterv`) of bf16 hidden states over the TP
   group of 4 (20 MoE layers per step under bounded replay; 20 `mfma_moe1` calls per step). Both go through pynccl -> RCCL
   (`S/distributed/parallel_state.py:1281-1310, 1465-1530`); the trace has zero aiter/custom/quick-reduce comm kernels in
   either engine (`ncclDevKernel_Generic_1` only) [FH: kernel-name scan of `T/*TP-0*` and `VT/dp0*`].
2. **Per-call transfer floor is the same as vLLM's** [FH computed, `D_scripts/nccl_floor2.py`, full 16k steps]:
   | | big calls/step | big-call p10 | median | sum(min(x, 3.0 ms)) | excess over 3.0 ms/call | NCCL total |
   |---|---|---|---|---|---|---|
   | SGLang r0 / r1 / r2 / r3 (steps 2-6) | 40 | 3.20 / 3.14 / 3.14 / 3.21 | 3.42 / 3.42 / 3.36 / 3.49 | 120.0 | 53.1 / 40.8 / 56.4 / 74.1 | 175.8 / 163.5 / 179.6 / 197.3 |
   | vLLM dp0 (3 steps) / dp1 (10 steps) | 40 | 2.94 / 2.95 | 2.99 / 3.00 | 119.1 / 119.4 | 0.2 / 1.3 | 124.0 / 124.6 |
   So SGLang's ~52 ms/step comm excess over vLLM is **not** a bandwidth deficit: it is the part of each collective above a
   ~3.0-3.2 ms floor (individual calls of 4.5-18 ms, rank- and position-dependent, e.g. rank 3 has 17-18 ms calls at
   positions 5/17/29) [FH: `D_scripts/nccl_calls3.py` output]. Whether that excess is cross-rank skew wait or an RCCL
   inefficiency is **not settled** (measurement: align the 40 calls across the 4 ranks by start time; and an RCCL microbench,
   see 1.3).
3. Bytes arithmetic [2H]: each rank contributes 16,384 x 5,120 x 2 B = 168 MB per call. SGLang AG (4 ranks) receives 3 x 168 =
   503 MB in ~3.2 ms (~157 GB/s inbound, i.e. ~3 xGMI links in parallel); vLLM AG (2 ranks) receives 168 MB in ~3.0 ms
   (~56 GB/s, one link; llying measured 53-54 GB/s per direction on the shared link [2H, his text]). Per own token the
   transfer cost is the same in both engines; group 4 does not cost more per call on a full xGMI mesh.
4. Consequence for "alternatives" [2H]: library swaps that only raise bandwidth (QuickReduce, MSCCL++, RCCL channel/protocol
   tuning) can at best attack the ~120 ms floor that vLLM also pays; closing the gap to vLLM needs the ~40-75 ms excess
   removed (rank balance, combine implementation, overlap); going below vLLM needs fewer bytes (fp8/mxfp8 gather, a2a).

---

## 1. What exactly runs (code facts)

1.1 Gather leg [FH]: `_dp_gather_via_all_gatherv` (`S/layers/dp_attention.py:937-967`) -> `tp_group.all_gatherv` ->
pynccl. When all per-rank sizes are equal it collapses to one `ncclAllGather`; otherwise it is a grouped `ncclBroadcast` per
root (`S/distributed/device_communicators/pynccl.py:216-240`, size collapse in `parallel_state.py:1490-1492`).

1.2 Combine leg [FH]: `dp_reduce_scatter_tensor` -> `reduce_scatterv(sizes=...)` (`S/layers/dp_attention.py:1126-1134`) ->
`pynccl_comm.reduce_scatter(output, input_, sizes=sizes)` (`parallel_state.py:1281-1310`). **There is no equal-size collapse
here**, so even with 4 x 16,384 rows it issues a grouped `ncclReduce` to each root (`pynccl.py:261-278`), not
`ncclReduceScatter`. vLLM collapses uniform sizes and calls `pynccl_comm.reduce_scatter` -> `ncclReduceScatter`
(`V/vllm/distributed/device_communicators/cuda_communicator.py:676-713`). Trace correlate [FH, `nccl_calls3.py`]: alternating
big calls, even positions (gather, if the alternation holds [2H]) median 3.17-3.43 ms, odd positions (combine) 3.57-4.49 ms on
the 4 ranks; vLLM 3.02 / 2.96. Effect of grouped-reduce vs reduce-scatter in RCCL at 671 MB on 4 MI355X ranks: **not measured**.

1.3 The aiter custom paths that exist in the image do not fire at P [FH]: `SGLANG_DP_USE_REDUCE_SCATTER` routes to the aiter
custom reduce-scatter only on the equal-chunk MAX_LEN path (`parallel_state.py:1186-1229`; `moe_transport.py:142-150` excludes
it when gatherv is active) and only when `should_custom_ar` accepts the size; SGLang's own custom-AR cap on HIP is 16 MB
(`S/distributed/device_communicators/custom_all_reduce.py:44-47`), P messages are 168 MB per rank / 671 MB total.
`SGLANG_USE_AITER_AG` likewise is bypassed by `all_gatherv`, which calls pynccl directly (`parallel_state.py:1477`).

1.4 Shared expert [FH]: with `SGLANG_DP_SHARED_EXPERT_LOCAL=1` the shared expert runs on local rows *before* the gather, on the
same stream, serially (`S/models/deepseek_common/moe_transport.py:178-180`). No overlap with the gather.

1.5 Per-rank compute spread [FH, `moe_skew.py`, steps 2-5]: routed MoE kernel time per step 86-92 ms across the 4 ranks, sparse
MLA 71-73 ms. Per-layer skew (what a collective actually waits on) is not resolved by these per-step sums.

---

## 2. Alternatives (one row each; "targets" = floor (bytes) / excess (wait) / hide (overlap))

### 2A. Fewer bytes on the wire

| # | What | Replaces | In our image? | DSv4.1 / ROCm status | Published effect (cached sources) | Risk | Targets |
|---|---|---|---|---|---|---|---|
| A1 | `SGLANG_ENABLE_DP_GATHER_FP8=1` (fp8-e4m3 group-128 gather, uint8 over NCCL, then dequant) | bf16 gather leg; combine stays bf16 (NCCL SUM has no fp8) | env + code present, default off [FH `S/environ.py`, `dp_attention.py:860-890, 955-966`] | **Crashes on HIP for V4.1 in this code**: the plain path ends in the CUDA-only `per_token_group_quant` (`debug/sgl6be/python/sglang/kernels/ops/quantization/fp8_kernel.py:629`, no HIP branch before it) - matches the traceback in sglang #51209 (open, 2026-11-18, +12-line fix) [FH `debug/sglpr2/51209.json`]; #51265 also carries the fix [FH] | #51265 GSM8K 0.911 with coalesce + fp8 gather, DEP2 MI355X; no isolated speed number [FH `debug/sglpr/51265.json`] | lossy (router and any non-local consumer see rounded values); needs the #51209 patch | floor: gather 20 x ~3.2 ms -> roughly half plus quant/dequant [2H, unmeasured] |
| A2 | sglang #51269 `SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL`: route + MXFP8-quantize local rows, gather fp8 rows + e8m0 scales + top-k ids/weights in one grouped all_gatherv | bf16 gather + per-row router on gathered rows + requant inside fused_moe | **no** (env absent in `S/environ.py`) [FH]; open PR stacked on #51266 | needs shared expert on local rows + aiter MoE runner (we have both) [FH PR body] | DEP2 2x MI355X: 16k prefill step 375.0 -> 365.8 ms; agentic c256 +4.5% / +1.3% (GPUs swapped); GSM8K 0.903 [FH `debug/sglpr/51269.json`] | port effort (2 stacked PRs); gatherv path only | floor (gather ~halved) + removes duplicated router/quant compute |
| A3 | Quantized combine: QuickReduce (INT8/INT6/INT4 all-reduce, `S/distributed/device_communicators/quick_all_reduce.py`) in place of reduce-scatter | bf16 combine | QR present, gfx95 supported, world 2/4/8, max 2 GB default (`quick_all_reduce.py:29-35, 53, 197-208`) [FH]; **not wired** to the DP combine | an all-reduce moves ~2x the bytes of a reduce-scatter; INT4 would be ~0.5x RS-bf16 bytes [2H]; untested on MoE outputs | none for this use [no cached source] | accuracy on the summed expert outputs; new code | floor, combine leg only |
| A4 | MoE all-to-all: `--moe-a2a-backend mori` (MoRI-EP) | AG + RS of all rows -> dispatch/combine of routed rows only | dispatcher present, fp8 / mxfp8 dispatch, fp8 / fp8_direct_cast / fp4 combine (`S/layers/moe/token_dispatcher/moriep.py:250-261`) [FH] | (a) V4.1 with vision layers and without `--language-model-only` requires `moe_a2a_backend none` on HIP (`S/models/deepseek_v4.py:4836-4850`) [FH]; vLLM P runs `--language-model-only` [FH `VT/prefill.cmd`]; whether our SGLang P passes it: open; (b) chunk 16,384 needs `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK>=16384` (default 4096) (`S/arg_groups/moe_hook.py:645-655`) [FH]; (c) not run on our stack | none cached for DSv4.1 prefill on MI355X | buffer memory (16k tokens x hidden per rank) vs HBM with HiCache on; EP load skew remains; **user decision (different component from KV transfer)** | floor: expected distinct remote EP ranks per token for top-6 over EP4 = 4(1-(3/4)^6)-1 = 2.29 vs 3 for AG -> ~0.76x bf16 bytes, ~0.38x with fp8 dispatch [2H, uniform routing assumed] |
| A5 | `--moe-a2a-backend megamoe` on HIP (aiter MegaMoEv2: dispatch + expert GEMMs + combine in one kernel) | same as A4 plus GEMM fusion | hook accepts HIP ("On ROCm it runs aiter MegaMoEv2", `S/arg_groups/mega_moe_hook.py:36-44`); DSv4 listed as no-fallback arch (`:47-60`) [FH] | IX GB300 SGLang PD recipe uses megamoe on DEP2 prefill (CUDA) [FH `research/public_material.md` 2.2]; HIP + V4.1 + vision gate as A4 (`deepseek_v4.py:4843-4849` allows megamoe only on CUDA for vision) [FH] | none cached for MI355X | unvalidated; no TBO/SBO decomposition (`mega_moe_hook.py:28-34`) | floor + MoE compute; **user decision** |
| A6 | DeepEP (ROCm ports) | as A4 | `deepep.py` / `deepep_v2.py` dispatchers present [FH ls]; whether a ROCm DeepEP build is in the image: not checked | deepep_v2 needs `moe-runner-backend deep_gemm` (`moe_hook.py:489-507`) [FH] -> CUDA-only path [2H] | none cached | - | **user decision**; low priority given MoRI-EP is AMD's maintained a2a [2H] |

### 2B. Remove the excess (skew wait / combine implementation)

| # | What | In image? | Evidence / published | Risk | Targets |
|---|---|---|---|---|---|
| B1 | Collapse equal sizes in `reduce_scatterv` to `ncclReduceScatter` (vLLM behaviour, 1.2) | 3-line patch in `parallel_state.py:1294-1305` | odd-position (combine) calls are the slower ones on all 4 ranks [FH 1.2]; RCCL grouped-reduce vs reduce-scatter cost: unmeasured | low (same math; P sizes are equal at full chunks, unequal on partial chunks keep the grouped path) | excess on the combine leg |
| B2 | Smaller P groups: TP2 / DPA2 / EP2 engines (2 per node-half) instead of TP4 DPA4 EP4 | config only | DeepSeek official: prefill "use the smallest EP/DP that HBM allows ... smaller groups improve DP and EP load balance and reduce NVLink traffic", EPLB moe_lb 1.074 (EP4DP4) vs 1.045 (EP2DP2) [FH `debug/web/deepinfer_deploy_qa.md` via `research/public_material.md` 2.1]; IX GB300 recipe = N x DEP2 prefill [FH same file 2.2]; vLLM P is DP2 [FH]. Per-call floor unchanged on a full mesh [2H, section 0.3]; the max-of-2 wait replaces max-of-4 [2H] | per-GPU expert weights double (EP2) -> less KV/HiCache device room; HiCache must stay on - capacity check needed | excess |
| B3 | MoE-TP instead of EP over the 4 ranks (`--ep-size 1`, every rank holds 1/4 of every expert) | config only | balanced by construction (what vLLM's MoE-TP2 does) [2H]; LMSYS H20 blog: TP MoE +5.9% vs EP4 without a2a (Hopper, PD 1P1D, c24) [FH `debug/web/2026-11-19-deepseek-v41-h20.txt`]; aiter fp4 MoE kernel tuning at N/4: unknown | GEMM efficiency at smaller N; fp4 MoE TP config availability | excess (MoE skew) |
| B4 | Prefill EPLB / redundant experts | not checked for V4.1 on HIP; shared-expert fusion under EP only for DeepEP/MegaMoE slots (`S/models/deepseek_v4.py:5034-5039`) [FH] | DeepSeek: 4 redundant experts/GPU, moe_lb 1.074 at EP4 [FH via public_material 2.1] | unknown support | excess |
| B5 | sglang #51265 prefill coalescer (`--prefill-delayer-mode coalesce`) | no (not in `S/server_args.py`) [FH grep] | DEP2 MI355X c128: 229,469 -> 235,185 tok/s (+2.5%) [FH PR body] | our trace already has 16,384 tokens on every rank per step, so step-level token imbalance is not what this trace shows [FH L6b]; relevance to the per-layer excess: unknown | step-level balance |

### 2C. Hide comm behind compute

| # | What | In image? | Status | Published | Targets |
|---|---|---|---|---|---|
| C1 | Shared expert on a side stream, overlapped with the gather (llying R15-R19 for vLLM) | SGLang runs it serially before the gather (1.4) [FH] | llying: 2-GPU microbench at P size, all-gather 3.071 ms, shared-expert FP8 GEMMs 0.621 ms, overlapped 3.075 ms (GEMM fully hidden); in-engine needed a high-priority aux stream because HIP maps streams to 4 HW queues by creation order (`AUX_STREAM_PRIORITY=1`; 74% of moved GEMM time overlapped RCCL); end-to-end R19 result not recorded [FH `debug/llying_fb00ff0/EXPERIMENT.zh-CN.md:609-637`, `research/llying_latest.md:23,69`] | ~0.6 ms x 20 MoE layers = ~12 ms/step [2H; llying's "40 layers / 26 ms" counts 40, our trace has 20 MoE layers per step] |
| C2 | Two-batch overlap (SGLang TBO) | code exists (`OverlappedMoeTransport`, `dp_reduce_scatterv_async` on a comm stream: `S/models/deepseek_common/moe_transport.py:301-460`, `S/layers/dp_attention.py:1240-1275`) | **rejected for DeepSeek-V4.1** by `validate_deepseek_v41_features` (`S/arg_groups/deepseek_v4_hook.py:428`) [FH]; mori TBO kernels: sglang #44492 open [FH `debug/sglpr2/list_since1111.tsv`] | none cached for V4.1 | hide (both legs) |
| C3 | Single-batch overlap (SBO) | `batch_overlap/single_batch_overlap.py` present | not referenced in `S/models/deepseek_v4.py` [FH grep] | - | hide |
| C4 | vLLM DBO (dual-batch overlap) | vLLM has `enable_dbo` (`V/vllm/config/parallel.py:391-401`) and uses a high-priority stream on ROCm (`V/vllm/v1/worker/ubatching.py:267-271`) [FH] | llying's P command does not enable it [FH `VT/prefill.cmd`]; so vLLM's 124 ms comm is **not** overlapped either [FH trace: kernel sum ~= wall] | - | reference only |

### 2D. Library-level options that do not apply to P at these sizes

| # | What | Why it does not apply here | Where it does |
|---|---|---|---|
| D1 | aiter custom all-reduce / all-gather / reduce-scatter, fused all-reduce + RMSNorm (`parallel_state.py:842-890`) | P has no TP all-reduce on the hot path (attention TP = 1 under DPA4); AG/RS take the pynccl gatherv path; messages 168-671 MB vs a 16 MB custom cap [FH 1.3]; trace has no such kernels [FH] | decode (small messages) |
| D2 | QuickReduce as an all-reduce (`ROCM_QUICK_REDUCE_QUANTIZATION=INT8` is already set in `s3_pd_lib.sh:96`) | no all-reduce at P [FH trace] | decode / TP-attention configs; see A3 for a combine variant |
| D3 | torch symmetric-memory all-reduce (`S/distributed/device_communicators/torch_symm_mem.py`) | all-reduce only; size table keyed by CUDA compute capability 9/10 (`all_reduce_utils.py:3-15`) [FH] - no ROCm entry seen | CUDA |
| D4 | MSCCL++ (`pymscclpp.py`, `should_mscclpp_allgather`) / RCCL's built-in MSCCL | gatherv bypasses it; at 168 MB per rank the floor is already ~3 links' worth [2H 0.3] | small-message collectives |
| D5 | RCCL env tuning (channels, protocol) | floor equals vLLM's single-link figure x3 links [2H]; upside on the floor looks small; not measured | worth one microbench only if A/B options fail |
| D6 | sglang #43480 "fuse wo_b GEMM with its all-reduce via mori cco" (open) | needs attention TP > 1 | TP-attention prefill/decode |

---

## 3. Suggested order (for the user to decide; nothing here is measured end to end)

1. Measure first (cheap, no engine change): (a) per-call start-time alignment across the 4 SGLang ranks for the 40 big calls
   (splits excess into skew wait vs transfer); (b) RCCL microbench on 4 MI355X GPUs, 671 MB bf16: grouped `ncclReduce` x4 vs
   `ncclReduceScatter` vs `ncclAllGather` (B1 go/no-go).
2. B1 (3-line patch) and C1 (side-stream shared expert, with high-priority stream per llying) - both small, in-image.
3. A1 with the #51209 fix, then A2 (#51269 port) - fewer bytes; accuracy-gated (perf-phase rule: bench directly, report GSM8K
   only if asked).
4. B2 (DPA2 engines) as a shape A/B, with HiCache on and a KV/HiCache capacity check.
5. A4/A5 (MoRI-EP / MegaMoE) only after the user decides on the MoE a2a component; first check `--language-model-only` on P.

## 4. Open questions
- Is the SGLang P run started with `--language-model-only`? (gates A4/A5; vLLM's is).
- Is the excess skew wait or RCCL cost? (section 3.1a/b)
- RCCL version in image `v0.5.23-rocm10-mi35x-20261111` and its algorithm choice for 4 ranks on the 8-GPU mesh (NCCL_DEBUG=INFO).
- Public ROCm numbers for QuickReduce / MoRI-EP / MSCCL++: web search unavailable in this run.
