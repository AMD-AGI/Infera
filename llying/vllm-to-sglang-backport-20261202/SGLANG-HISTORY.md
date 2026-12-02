# GLM-5.2-MXFP4 on Infera SGLang (MI355X, PD, InferenceX AgentX): the SGLang side, for the vLLM gap analysis

Sources:
- Branch `origin/dev/pd_opt/glm_5.2_agentx`, read from a detached worktree at `/tmp/sgl-wt`. Paths below are relative to it unless marked.
- PR #235 head branch `origin/feat/sglang-pd-glm5.2-agentx`. Kit at `examples/sglang_pd_glm5.2_agentx/`; head `a1f49449`, 2026-11-06.

Conventions:
- Throughput is AgentX tok/s/GPU over all of the deployment's GPUs, counting cache-hit input. More than 99% of it is input tokens; output is about 0.76% (`llying/dp-graph-variant-fix-aus-20261103/BOTTLENECK-PP8-20261109.zh-CN.md` §1.5).
- Interactivity is per-user tok/s, quoted as p50 / p90.
- All perf numbers use forced MTP acceptance: 2.99 at K3, 3.33 at K4, 3.61 at K5.
- Single runs are noisy: ±1% on the same node pair. The same config differed by up to 3–4% across node pairs (prefill chunk time 323 vs 362 ms, cause unknown). Sources: `.../MEGATP-SUMMARY-20261111.zh-CN.md` §3.4 and `.../REVIEW-20261112.zh-CN.md` §4.
- Most docs are in Chinese; numbers are quoted as written.

---

## 1. The final P4D4 recipe in PR #235

All of this comes from the kit's `engine/worker.sh`, `engine/up.sh`, `env.sh` and `README.md`.

**Image.**
- Infera `deploy/docker/Dockerfile.sglang`, pinned to `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` (SGLang v0.5.22 nightly, ROCm 7.2).
- PR #235's results used Infera main `44a294f8`. The README "Validation" section used `fdbafb60`.
- The image bakes in these patches:
  - GLM-5.2 DSA set: `patch_dsa_indexer_hip_dp_padded_rows.py`, `dsa_dp_sync.diff`, `v0522/dsa_page_table_rows.diff`, and the NextN fused-shared-experts arch patch.
  - Decode radix + spec patch: `patch_decode_radix_spec.py`.
  - Prefill non-final chunk KV wait event.
  - Responses-API tool-args patch.
  - Pipeline-stage patch: `deepseek_v2.py`, so middle PP stages don't read an embedding.
  - Mooncake patches: `rdma_dest_local_rail`, `rdma_ack_timeout`, `rdma_batch_register`, and `transfer_engine_impl.diff`, which applies to vLLM/ATOM only.
  - Paths: `deploy/docker/patches/{sglang_dsa,sglang_decode_radix_spec,sglang_disagg,mooncake_cpp}` on the PR branch.

### 1.1 Topology
- **4+4 shape:** one prefill TP1 × PP4 on 4 GPUs, plus one decode TP4 with DP4 attention (EP1) on 4 GPUs. 8 GPUs, one or two nodes.
- **Other shapes the kit supports:**
  - 2P1D: `PREFILL_WORKERS=2`, 8-GPU TP8/DP8 decode, 16 GPUs.
  - 1P2D: `DECODE_WORKERS=2`, 12 GPUs.

### 1.2 Arguments common to both roles
- `--ep-size 1 --kv-cache-dtype fp8_e4m3`
- `--dsa-prefill-backend triton --dsa-decode-backend triton`
- `--max-running-requests 256`
- `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`. This is the checkpoint's own default; SGLang's default is False.
- `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion`
- `--reasoning-parser glm45 --tool-call-parser glm47`
- `--enable-metrics --enable-cache-report --watchdog-timeout 3600`
- `--disaggregation-transfer-backend mooncake --disaggregation-ib-device ionic_0..7`
- `--discovery-backend etcd --request-transport http --kv-event-transport zmq`
- EAGLE on **both** roles: `--speculative-algorithm EAGLE --speculative-num-steps $MTP_STEPS --speculative-eagle-topk 1 --speculative-num-draft-tokens $((MTP_STEPS+1))`. The default is K=3; K=3/4/5 are allowed.
  - The prefill needs the EAGLE flags so the KV transfer carries draft-layer KV and DSA index-K.
  - Without them, the decode draft reads uninitialized KV and its top-k scatter runs 15–170× slower. On v0.5.21 that was 48.7 vs 36.5 ms/step at 6 requests on the busiest rank (README note 10).
  - The cost is one more layer on the prefill: about 4.6 GB per GPU, 6.6% less KV.
- Page size is not set, so the SGLang default applies. The docs describe 64-token pages for HiCache (`llying/todo.md`). Not stated explicitly for the decode.
- The MoE all-to-all backend is not set: no `--moe-a2a-backend`, EP1. MoE runs TP inside each role.

### 1.3 Prefill (TP1 × PP4)

Arguments:
- `--tp-size 1 --pp-size 4 --disable-overlap-schedule --pp-async-batch-depth 1 --disable-custom-all-reduce`
- `--chunked-prefill-size 8192 --max-prefill-tokens 8192 --mem-fraction-static 0.88`
- `--schedule-policy shortest-prefill-first`
- `--enable-kv-events --kv-events on`, plus a KV snapshot port
- `--enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5 --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first`. HiCache is 250 GB of host memory per stage, about 82% of InferenceX's DRAM budget (`llying/best-4p4-51k-20261103/README.zh-CN.md` §1).

Environment:
- `SGLANG_PP_LAYER_PARTITION=20,20,20,18`. The model has 78 layers; the last stage also holds the LM head and NextN.
- `SGLANG_OPT_USE_TOPK_V2=true`
- `SGLANG_PP_COMM_OVERLAP=1`
- `SGLANG_EVICT_HEADROOM_TOKENS=524288`
- `SGLANG_HICACHE_BACKUP_BLOCK_QUOTA=16`
- `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`

Patches mounted as whole files: `pp-chunk-wait`, `evict-headroom`, `hicache-backup-quota` (see §1.7).

### 1.4 Decode (TP4, DP4 attention)

Arguments:
- `--tp-size 4 --dp-size 4 --enable-dp-attention --chunked-prefill-size 32768`
- `--mem-fraction-static 0.95 --cuda-graph-max-bs-decode 256`
- `--tokenizer-worker-num 4 --stream-interval 30`
- `--no-enable-kv-events --kv-events off`

Notes on what the decode leaves at defaults:
- Custom all-reduce stays **on**, because `--disable-custom-all-reduce` is absent.
- The overlap scheduler stays at its default, i.e. on. No doc measured it on the decode.

Environment:
- `SGLANG_OPT_USE_TOPK_V2=false`. This selects the v1 top-k so the KF top-k engages.
- `SGLANG_USE_ROCM700A=0`. The MoE gather and combine use aiter all-gather and reduce-scatter inside the graph; the patch in §1.7 is required for this.
- `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`
- `SGLANG_GLM_NEXTN_MOE_PTPC=1` when `DRAFT_MOE_FP8=1` (the default).
- Optional `SGLANG_SIMULATE_ACC_LEN=<2.99|3.33|3.61>` with `SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.

Overlays and data:
- KF overlay: `PYTHONPATH=/kf_overlay YIHOU_KF_SPARSE=1 YIHOU_KF_INDEXER=1 YIHOU_KF_MOE=1`. `YIHOU_KF_FUSED_INDEXER` is not set.
- Tuned aiter BF16 GEMM CSVs mounted into `aiter/configs/model_configs/`: `yihou_glm52_dpa_bf16_tuned_gemm.csv` and `yihou_glm52_ptpc_bf16_tuned_gemm.csv`.

### 1.5 Environment on both roles
- `SGLANG_DP_USE_GATHERV=1`, `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0`, `AITER_USE_FLYDSL_MOE_SORTING=1`
- `HSA_NO_SCRATCH_RECLAIM=1`, `HIP_FORCE_DEV_KERNARG=1`, `NCCL_IB_DISABLE=1`, `SAFETENSORS_FAST_GPU=1`, `PYTHONHASHSEED=0`
- Mooncake: `MC_DISABLE_HIP=1`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`, `MC_MAX_MR_SIZE=1073741824`, `MC_GID_INDEX=1`, `MC_TE_FILTERS=<rails>`
- Disaggregation timeouts: `SGLANG_DISAGGREGATION_{BOOTSTRAP,WAITING}_TIMEOUT=1800`
- `SGLANG_TIMEOUT_KEEP_ALIVE=900`

### 1.6 Router (`engine/up.sh`)
- `python3 -m infera.server --router-backend rust --router-policy kv-aware`
- `--kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2`
- `--session-affinity prefill`, keyed on the `x-session-id` header
- `--pd-prefill-guard-release completion` (this is "R1")
- `--decode-input-demand on` (this is "R2")
- `--decode-request-weight $DECODE_REQUEST_WEIGHT`:
  - The kit default is 0.
  - **The published Pareto used 400000.** That value comes from a step-time fit in which one request ≈ 423,308 tokens (`RESULT.zh-CN.md` §4.5).

### 1.7 The five whole-file patches (kit `patches/`, with md5 checks in `BASE_MD5SUMS`)

| group | role | what | upstream |
|---|---|---|---|
| `dsa-graph-variant` (6 files: graph_variants, decode_cuda_graph_runner, forward_batch_info, schedule_batch, dp_attn, two_batch_overlap) | decode | Captures one TARGET_VERIFY graph and picks the decode dense/sparse variant from the max seq len over all DP ranks. This fixes garbling with aiter collectives, and it removes the `.item()` in `select()`. | sglang#48302 (open; approved by Jacob0226 on 11-19) |
| `draft-moe-fp8` (`models/glm4_moe.py`) | decode | Quantizes the fused NextN experts as FP8. Without it, real acceptance was about 1.2. | backport of sglang#45800 |
| `pp-chunk-wait` (`disaggregation/prefill.py`) | prefill | With PP, the KV sender waits on an event recorded after the chunk launches. | Infera only (overlaps sglang#45524) |
| `evict-headroom` (`mem_cache/unified_radix_cache.py`) | prefill | Each write_back eviction frees at least 512K tokens. | sglang#48047 |
| `hicache-backup-quota` (`pool_host/{mla,dsa}.py`) | prefill | The D2H write-back kernel uses 16 workgroups instead of 2. | sglang#48042 |

### 1.8 KF (KernelForge) kernels, decode only (kit `kf_overlay/yihou_kf/`)

| kernel | `YIHOU_KF_SPARSE` | `YIHOU_KF_INDEXER` | `YIHOU_KF_MOE` |
|---|---|---|---|
| what it replaces | `triton_sparse_mla_fwd` (sparse MLA) | `aiter_paged_mqa_logits` (indexer scoring) and `DSATopKBackend.topk_transform` (top-k) | `AiterRunnerCore.run` (a4w4 MXFP4 MoE) |
| upstream | sglang#47278 | sglang#47897 and #47872 | none |

Coverage limits and known issues:
- **Shape coverage.** KF MoE was validated for TP4 shapes, M 97–512 (`_DECODE_M_LO/_HI` in `kf_moe.py`), with a gate around M ≤ 455 noted in the docs. At TP8 the gemm1 falls back to aiter.
- **Fused indexer.** It handles ≤ 48 rows and is not used (`kf_fused_indexer.py`, sglang#47276).
- **Correctness risk, unresolved.** KF top-k keeps at most 8,192 candidates per row and has no overflow fallback. Its author saw it overflow on real inputs at 670K–700K context. Whether our p95 context of 440K–520K triggers it was never checked (`llying/dp-graph-variant-fix-aus-20261103/KNOWLEDGE-EXTRACT-20261113.zh-CN.md` §1.3).

### 1.9 Published results (PR #235)

| point | tok/s/GPU | interactivity p50 / p90 | TTFT p90 |
|---|---|---|---|
| K5 C32 | 23,530 | 121.6 / 106.8 | 2.39 s |
| K5 C48 | 32,819 | 108.0 / 97.8 | 2.76 s |
| K5 C64 | 43,245 | 91.3 / 81.6 | 3.92 s |
| K3 C88 | 50,650 | 76.1 / 69.3 | 6.91 s |
| K3 C104 | 53,460 | 73.0 / 65.4 | 11.27 s |

Conditions: one node, DP balance weight 400k, image `44a294f8`.

The same kit and image on two nodes gave 53,055 at K3 C104. The earlier two-node package scored **53,666 @ 70.8 / 61.9**, with TTFT p50/p90 4.12 / 9.28 s and ITL p50 / p90 14.1 / 16.2 ms. The two-node run had no DP balance (weight 0); the README reference table is from this run.

What each piece was worth, two nodes at C104 (README "Recipe"):

| change | tok/s/GPU |
|---|---|
| without dsa-graph-variant, with `ROCM700A=1` (garbles under load) | 50,797 |
| + graph-variant patch | 51,477 |
| + `ROCM700A=0`, with the draft MoE in BF16 | 52,830 |
| + `DRAFT_MOE_FP8=1` | 53,666 |

**InferenceX-submittable variants.**
- `DRAFT_MOE_FP8=0` is required (draft-precision rule, Check 13). It scores 52,830.
- The KF overlay, the patches and the GEMM CSVs are also not allowed until they are upstream or in a released image.
- Real acceptance at K3 was 3.59–3.69 across validations, against the forced 2.99.

---

## 2. Where the time goes (P4D4 at C88–C104)

### 2.1 The benchmark's structure caps server-side gains

AgentX is a closed-loop replay, so throughput = concurrency ÷ (GPUs × lane cycle).

**E10-era split (lane time).** Roughly 50% trace think/tool gaps, 34% decode, 16% TTFT. Only about 51.8 of 104 lanes had a request in flight. Measured elasticities:
- 10% faster decode ≈ +3.4% throughput.
- TTFT −14% (E9) gave only +0.7%, because about 2/3 of requests are parallel sub-agents off the critical path.
- Source: `llying/prefill-opt-20261027/README.zh-CN.md`, section 10-30 16:10.

**Later split (per request, 4+4 C104, two nodes, cycle 29.8 s).**

| | seconds | share |
|---|---|---|
| TTFT | 5.7 | 19% |
| decode | 14.2 | 48% |
| other (trace gaps) | 9.9 | — |

Source: `BOTTLENECK-PP8-20261109.zh-CN.md` §3 and `REVIEW-20261112.zh-CN.md` §1.

### 2.2 Which side limits at C88 / C104

The verdict shifted over time as the stack changed. In order:

1. **10-29, E1 stack, C104** (`prefill-opt` section 10-29 03:40):
   - The prefill had a computable queue 75% of the seconds; decode prealloc queued 70% of the seconds.
   - The prefill was idle while decode prealloc queued only 5% of the time.
   - Decode KV use averaged 0.86, of which 0.23 was pre-reserved for requests still queued, computing or transferring in the prefill.
   - Verdict: "root cause in prefill throughput". Decode prealloc waits are mostly downstream, amplified by allocate-before-prefill.
2. **11-03, E10, C104, 51,374** (`best-4p4-51k-20261103/README.zh-CN.md` conclusion 2): "the bottleneck moved from prefill to decode".
   - Decode KV use averaged 0.82 per rank; it was ≥ 0.97 for 25% of the time.
   - The prefill was queued 59% of the time and its GPU was about 50% busy.
3. **11-04, best config, two nodes** (`RESULT.zh-CN.md` §4.8):
   - C104 53,666: prefill queued 66% of the time, mean queue 3.45. Decode running median 49, busiest rank 16, prealloc wait 2.6, transfer wait 17.0.
   - C112 52,478 (−2.2%): prefill queued 86%, mean 5.19; prealloc wait 7.4.
   - **"C104 is the 4+4 peak: at C112 both legs are saturated."**
   - `REVIEW-20261112` labels the 4+4 bottleneck as **decode**; 2P1D and PP8 are prefill-bound.
4. **yihou llrepro line** (`yihou/glm52.llrepro-c96-bottleneck.packup_20261026`, `...c104-conc...`):
   - At C96 the decode is bound by compute and KV capacity: GPU 100%, VRAM 286–288 of 288 GiB, KV 0.90, prealloc-wait fraction 0.59. Prefill GPU was 61–81%.
   - At C104: KV 0.92, prealloc 0.58.
   - In the garble-free variant (PP comm overlap off, custom AR off), the stack is prefill-bound and peaks at C88 with 44,245.
5. **Decode KV per request.** A PD decode has no prefix cache, so every request holds its whole context (about 100K–250K tokens). The decode KV pool is a hard cap on concurrency (`BOTTLENECK-PP8` §4a).
   - TP4 decode pool `max_total_num_tokens`: 3,093,376 per rank with the FP8 draft fix, vs 3,043,072 with a BF16 draft (`RESULT` §4.3).

Summary: at C104 the 4+4 sits at the knee where both legs saturate. The decode is the binding leg in step time and KV capacity, and prefill queueing (66%) is close behind.

### 2.3 Decode step: fits and breakdown (TP4, K3, 4 rows per request)

**Step-time fits from logs.**
- E10: step ≈ 25.8 ms + 1.09 ms × requests on the busiest DP rank. Correlation with busiest-rank requests 0.943, own rank 0.692.
  - DP imbalance: busiest 16.7 vs mean 12.7 requests (1.31×). Perfect balance would cap the gain at −10% step.
  - Source: `prefill-opt` section 10-30 16:10.
- E11 + fix (scoreC): step = 21.3 + 0.70·max_req + 1.66·max_ctx(M) + 0.096·sum_req − 0.089·sum_ctx, R² 0.878 (`RESULT` §4.5).
- Measured steps: E11 42 ms with 17 on the busiest rank and 49 ms with 25 (E10: 45 / 52 ms). ITL p50 14.1–14.5 ms at forced acceptance 2.99.

**Roofline.**
- TP4 per-GPU weights: 113 + 6.9 GB.
- About 140 GB read per step: one verify plus four NextN passes.
- That gives a floor of about 21.6 ms at 6.5 TB/s, against the fit intercept of 21.3 ms. The fixed part already sits on the bandwidth roofline.
- Source: `RESULT` §5.

**Verify-graph breakdown, TP4 C104, E11 + fix** (`RESULT` §4.1 and §4.6; trace with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`). The 42.6 ms total is the §4.1 figure; the itemized rows mostly use the exact §4.6 per-kernel values, which sum to more than 42.6. MoE total 17.7 ms (§4.6 exact) vs 16.6 for the MoE GEMMs alone (§4.1).

| component | ms/step | detail |
|---|---|---|
| MoE gemm1 | 10.96 | KF `gemm1_a4w4_port..._i512_glm` |
| MoE gemm2 | 5.66 | atomic |
| MoE sort / quant | 1.11 | MoE GEMM at 5.81 TB/s, 73% of peak |
| all-gather (transfer + wait) | 2.83 (1.96 + 0.87) | |
| reduce-scatter (transfer + wait) | 2.32 (1.97 + 0.34) | collectives total 5.15–5.37 |
| dense GEMM | 7.89 | |
| sparse MLA | 6.82 | |
| indexer | 2.6–3.4 | 3.36 exact |
| norm | 1.19 | |
| other | about 5.4–6.4 | |
| draft graph / draft_extend (outside verify) | 2.1 / 2.2 | |

- Before E11 (10-30, E10, a 55.6 ms step): MoE 17.0, dense 8.0, **communication 8.0** (RCCL all-gather 42 µs + aiter all-reduce 55 µs + dp_scatter 10 µs per layer), sparse MLA 7.0, indexer 3.6, other 3.5, draft + draft_extend 4.7 (of which the FP8 MTP MoE was 1.9), eager 0.9, **GPU idle 3.0 (5%)**. Source: `prefill-opt` section 10-30 16:40.
- E11 cut communication from about 8 to about 4.3–5.2 ms, consistent with the 45 → 42 ms step change.
- yihou's 10-08 capture (TP4 K5, B=4/rank, 110K ISL, `yihou/glm52.decode-side-prefill-shapes.yihou_20261008`), as shares of verify: MoE gemm1 20.6%, collectives 13.4%, sparse MLA 12.4%, MoE gemm2 10.0%, o_proj 8.4%, q_b_proj 4.1%, indexer logits 3.3%, absorb BMM 3.2%, top-k 2.4%.

**GPU idle, scheduler and CPU overhead.**
- After the graph-variant fix, idle before the verify graph fell from 0.59 to 0.03 ms/step, because `select()`'s `.item()` is gone.
- Total GPU idle is 0.52–0.83 ms/step, 1.3–2% of the step (`RESULT` §4.1).
- The remaining idle is the DP-attention CPU sync `dp_attn.exchange_sync_rows` (gloo gather), worth about 0.25–0.4 ms/step: 0–5 gaps of about 3 ms per 40 steps.
  - The scheduler thread sits 39–50 ms inside this gather, i.e. a whole step, because ranks lockstep on the slowest. It normally overlaps the previous GPU step.
  - Judged not worth pursuing: at most about +0.4%.
- Earlier, a 39 ms ZMQ receive stall appeared occasionally (about 1 ms/step amortized; E10 trace). The later analysis found DP0's 34–47 ms gap was a profiler-start artifact.
- In TP8 traces the GPU has no idle: CPU waits about 32 ms per step on the GPU (`REANALYSIS-20261112` §1.2).
- **Kernel launch floor.** About 4 µs minimum per kernel. A verify graph has 1,191–2,082 kernels, of which 711–925 are under 6 µs, costing 3.2–4.3 ms/step (10–17% of verify). These figures are TP8 (`REANALYSIS` §4.4).
- **CPU-side items fixed earlier:**
  - The single TokenizerManager at 100% CPU on the decode: `--tokenizer-worker-num 4` gave +13.6% on 3P1D (`llying/3p1d-tp4-tp8-v0521-20261012`).
  - One decode CPU at 100% was the DP-controller busy-poll; a blocking poll (llr52) was neutral at 47,402.
  - `--stream-interval 30` and `CLIP_MAX_NEW_TOKENS_ESTIMATION=8` were roughly neutral, about +1% (yihou llr13/14).

**DP-attention imbalance and CUDA-graph padding.**
- Under DP attention every rank replays the graph of the busiest rank's batch, rounded up to a captured size.
- TP4 C88–C112: real rows / padded rows = 0.73–0.75; busiest rank p50 14–16, p90 20–24. With request-count balancing, 0.80–0.82 (`REANALYSIS` §3.1).
- Padded rows still run through MoE routing and GEMMs. On PP8 TP8, 42% of rows were padding. "Skip pad rows in kernels" was listed as an optimization; it is unquantified because real routing was never dumped.
- Capturing only 11 graph sizes (llr9c) made the step 50.5 → 60.1 ms because of padding to the next size, so it was rejected (`yihou/glm52.llrepro-atomdyn-tune.packup_20261025`).
- The step-vs-batch curve has steps in it. On TP8: 8 → 10 graph batch adds 3.2–4.3 ms, 16 → 18 adds 2.6–2.9 ms (`REANALYSIS` §3.3).

**MTP acceptance.**
- Real acceptance with the final recipe at K3: 3.59–3.69 (cap 4). Scoring forces 2.99.
- With the broken FP8 draft before #45800, acceptance was 1.13–1.35, invisible under forced acceptance (`RESULT` §4.3).
- yihou's real-acceptance probe (BF16 draft):
  - K5: 2.81 / 2.67 on synthetic AgentX-like prompts, 3.92 / 3.81 on real coding (greedy / sampled).
  - K3: 2.61 / 2.32 and 3.24 / 3.12.
  - "K3 beats K5 here only under the simulated acceptance pair 3.61 / 2.99" (`yihou/glm52.llrepro-k3-mtp.packup_20261026`).
- K choice by load, one node, C64 (`RESULT` §7.4):
  - K5/K3 step ratio is 1.09–1.13 at 1–3 requests on the busiest rank, 1.13–1.19 at 6–12, 1.21–1.23 at 14–18. Break-even is 3.61 / 2.99 = 1.207.
  - So K5 up to C64 (42,356 vs 41,557 for K3) and K3 from C88/C104.
  - K5 C88 at mem 0.95 crashed 3/3 with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`: K5 graphs leave 2.1 GB free vs 6.0 GB for K3. At mem 0.93 it gave 45,081 vs 50,316 for K3.

### 2.4 Prefill (TP1 × PP4)

**Capacity.**
- One PP4 prefill computes about 26K new tokens/s on cold prompts and sustains about 3.0 AgentX req/s. TP4 + DP4-attention saturated near 2.75 (kit README note 11).
- At C104 (two nodes): 16,735 uncached tok/s, about 4.2K per prefill GPU. 3.49 req/s, cache hit 96.11%, about 4,800 new tokens per request (`BOTTLENECK-PP8` §2).
- Stage time from logs: PP0→PP1 median 250 ms (p90 476), PP1→PP2 274, PP2→PP3 260.
- In the measurement phase: stage about 266 ms, PP0 2.40 batches/s, 6,976 new tokens and 2.24 requests per batch, about 105K cached tokens per batch, stage utilization about 62%.
  - The pipeline is not bubbled; idle time is lack of work (`BOTTLENECK-PP8` §4a).
  - Stage time is nearly independent of new-token count; it is dominated by cached long context (indexer over the whole context, sparse attention, HiCache load).
- PP latency cost: an isolated 66K-token cold prompt takes 37.5 s on PP4 vs 14.2 s on TP4/DPA4.
- 8K chunks keep TTFT p90 down: at 1P1D C88, 12.1 s with 8K vs 18.7 s with 16K.
- A 16K chunk measured −2.2% (yihou llr38: PP0 1.93 → 1.34 batch/s).

**Scheduler-thread bound before E1/E10** (`prefill-opt` section "10-27 晚", new trace):
- The prefill GPU was only 54% busy.
- Between steps, the scheduler thread spent 35% of its time in `hipEventSynchronize` inside HiCache write_back eviction (`writing_check`). 79% of that was waiting for the running forward to finish, because the write fence is `forward_stream`.
- The device pool was full, so almost every step evicted "just enough" (41 evictions per 30 steps).
- Metrics: 12,005 evictions, 1,686 s in total.
- **E1** (evict at least 512K tokens) gave +2.8%.
- **E10** (D2H write-back with 16 workgroups instead of 2): KV write-back per eviction 277 → 125 ms, which is 98% of PCIe at about 49 GB/s. Eviction means per stage went 456 / 308 / 355 / 331 → 358 / 195 / 259 / 225 ms, for +3.3% (51,374).
- After E10 the prefill still had about 46% of each eviction in synchronous write-back, but further eviction work (E9) did not convert to throughput.

**KV transfer.**
- Not the limit across nodes: transfer_kv p50 about 1.0–1.1 s, about 20 GiB/s per Mooncake call. KV transfer latency of about 1.5 s is roughly 4 PP iterations, a load floor rather than bandwidth; RDMA ran at 8.2% of line rate (yihou llr7r).
- On one node, Mooncake prefers its HIP/XGMI transport, which ran at about 1 GB/s under load and gave 40,807. `MC_DISABLE_HIP=1` (RDMA loopback) restored 53,209 (README note 12).
- The decode holds "transfer wait" requests (about 15–17 at C104) for KV of requests whose prefill has finished or is in flight.

**Hicache / PP bubbles.** No PP4 bubble (see above). HiCache sizing results are in §3.

---

## 3. Chronological optimization log (SGLang)

Shapes: P8D8 = TP8/DP8 prefill + TP8/DP8 decode. 1P1D in September is P4D4 (TP4/DPA4 each). "4+4" from 10-20 on is PP4 prefill + TP4/DPA4 decode. The "yihou" path prefix is omitted below where obvious.

### September (v0.5.19, K5 forced at 3.61)

| date | item | result | verdict | source |
|---|---|---|---|---|
| 09-18 | Isolated ionic rails: per-GPU NIC map plus DP-rank affinity | 0 cross-rail failures | adopted | `yihou/glm52-1p1d-samerail-c32-c40.packup_20260918` |
| 09-18 | MTP garbling under real acceptance (accept 1.25): decode custom AR on TP4/DP4 | AR off → coherent, accept about 2.9 | `--disable-custom-all-reduce` on decode then; mechanism unknown; TP8 not affected | `yihou/glm52-mtp-garbled-decode-rootcause.packup_20260918` |
| 09-19 | index_share=true → decode memory access faults (4 in 5 runs) | workaround index_share=false (about −0.3%) | root-caused 10-21 (idlefix, sglang#45483); then true | `yihou/dsa.topk.indexer.bug.analysis.md` |
| 09-19/20 | P4D4 concurrency sweep: C40 19,799 / C56 14,676 / C72 8,764 / C96 3,028 | KV/queue saturation | only C40 usable | `yihou/glm52-agentx-t2sweep-simacc.packup_20260920` |
| 09-20 | P8D8 sweep: C80 19,513, C112 19,014, C144 12,555 | prefill / KV-transfer side queues | — | `yihou/glm52.p8d8.agentx-sweep.packup_20260920` |
| 09-21 to 10-08 | Cross-rank transfer failures (2.1%): NIC drops under DMA back-pressure | Mooncake dest-local rail, dest-pinned HCA, `MC_IB_TIMEOUT=18`: 0 failures, +5.6% | adopted (Mooncake#4540/#4541) | `llying/cross-rank-rca-20260921` |
| 09-22 | AUS P8D8 C80 aligned 60 min: 20,517 | — | reference | `llying/glm52.1p1d.c80.aus.packup_20260922` |
| 09-23 | Router R1 (prefill guard released at completion): 20,166 → 21,264 | +5.44%, TTFT −23% | adopted | `llying/p8d8-adaptive-31625-20260923` |
| 09-23 | Same-node P4D4 + triton DSA + index_share: C40 21,032 | triton + index_share about +12.5% (not separated) | reference | `yihou/glm52.samenode-triton-idxshare.c40-full.packup_20260923` |
| 09-24 | Decode radix with MTP (`SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC`): +3.0%; plus decode HiCache −4.5% | — | radix adopted; decode HiCache rejected | `llying/decode-kv-aware-mtp-radix-20260924` |
| 09-24/28 | Router R2 (decode by input demand): −1% throughput, KV CV 0.44 → 0.18. R4 (prefill by outstanding work): **−31%**, loses cache affinity | — | R2 kept; R4 rejected | `llying/r1r4-4k-20260924` |
| 09-28 | Prefill session affinity | +2.15% output, TTFT −14%, ITL +6.7% | adopted | `llying/session-affinity-20260928` |
| 09-28 | Triton DSA instead of TileLang (B4): 22,756 (+5.9%) | — | adopted. A Dynamo-style first score (B1) was −2.45% and rejected | `llying/router-capacity-campaign-20260928`, `experiment-summary-20261008` |

### Early to mid October (v0.5.21)

| date | item | result | verdict | source |
|---|---|---|---|---|
| 10-08 | P8D4 (decode TP4): 19,259 (−14.5%) | decode KV-starved; affinity hot-spots ranks | rejected | `llying/b4-align-crsuse2-20261008` |
| 10-10/12 | v0.5.21 P4D4 baseline e2g C40: 22,114 (warm; fresh 19,640) | decode-bound (busy 93–96%); DP imbalance 1.39–1.54; fresh-stack steps 7–12% slower ("gap A" idle) | — | `yihou/glm52.oai-1p1d-v0521-agentx-c44_20261009.packup_20261012` |
| 10-12 | q1 (decode max-running 96, prefill mem 0.88): C48 22,306; C44 / C52 lower | prefill side limits | kept | `yihou/glm52.v0521-cap-c44c48.packup_20261013` |
| 10-12/14 | Decode in-flight KV cap ("runshare") | −3.8% / −2.2% | rejected | `yihou/glm52.v0521-decode-transfer-kvcap...` |
| 10-13 | Synthetic-expert arms: prefill device KV +36–51% → +13–16%; decode KV +33% → +5.8% | prefill KV is the main lever | — | `yihou/glm52.v0521-prefill-kv-bottleneck.packup_20261014` |
| 10-13 | `prefill_complete` (late decode allocation): inconsistent ±5% | later rejected for PP > 1 | abandoned | `yihou/glm52.v0521-prefill-complete.packup_20261014` |
| 10-13 | HiCache 50 GB vs 450 GB per rank | −9.1% | keep large HiCache | `yihou/glm52.v0521-hicache-sensitivity.packup_20261014` |
| 10-14 | Prefill mem 0.90: 23,127. `write_through_selective`: −4.8% | — | 0.90 kept then; wts rejected | `yihou/glm52.v0521-prefill-mem-hicache-policy.packup_20261014` |
| 10-12/15 | 3P1D (3 × TP4 prefill + TP8 decode): 20,545 → decode tokenizer workers 4 (+13.6%) → C192 31,829 | TokenizerManager CPU saturation found | tokenizer ×4 adopted | `llying/3p1d-tp4-tp8-v0521-20261012` |
| 10-15 | Aggregated TP4 + DPA4 (mixed): about 31–32K at best; DP spec coordination 27,607 | — | PD kept | `llying/agg-tp4dpa-138-v0521-20261015` |
| 10-14/19 | **OffloaderV2** (prefill MoE weights on host): prefill KV +16–33%; G4 C48 23,771 (vs 23,127) | C56/C64 no better | adopted on the TP4 prefill; **dropped for PP4: −19% (S3 21,025 vs S2 25,941)** | `yihou/glm52.v0521-offloaderv2*`, `yihou/glm52.llying-dcp-s1s3.packup_20261022` |
| 10-19 | 2P1D write_back vs write_through: +19.3%; shortest-prefill-first: +15.4% (35,377) | FCFS head-of-line blocking | both adopted | `llying/2p1d-aus-v0521-20261019` |
| 10-19 | Prefill without EAGLE flags → decode draft on uninitialized KV, 15–170× slower top-k | fixed by passing EAGLE flags to the prefill | adopted | same |
| 10-19/20 | Garbling in mixed TP4 + DPA4 (about 30% of answers): needs DPA + decode CUDA graph | `--disable-custom-all-reduce` fixes it; `SGLANG_OPT_USE_TOPK_V2=true` +8.6% | — | `llying/mix-v0522-correctness-20261019` |
| 10-19/20 | KV-transfer `SHARD=mix`: +7.5% | — | rejected by the user (P/D interference) | `yihou/glm52.v0521-g4tune-xfer.packup_20261020` |

### 10-20 to 10-23 (v0.5.22; PR #210 baseline, K5)

| item | result | verdict / source |
|---|---|---|
| PP4 (TP1 × PP4) prefill + prefill MTP: one PP4 saturates at about 3.0 req/s; 4+8 C112 29,540 | real acceptance 3.86 → 4.55 | adopted; `llying/2p1d-v0522-20261020` |
| TP4 vs TP8 decode at equal per-rank load | nearly equal step (@12: 65 / 65 ms) | same |
| **DCP4 decode on 4+4**: 30,903 vs DPA4 (**−17%**); step about 30% slower at equal load (71 vs 92 ms); about 6% less KV (index-K replicated) | first C80 runs crashed with HSA OOR | **rejected**; `llying/2p1d-v0522-20261020`, `dcp4-pd-analysis-20261022` |
| DCP4 PD (colleague's branch): best 18,321 vs 22,114 DPA4 (0.83×). DP2 × DCP2 garbles in graph mode | allocator fix (empty_cache) → 27,685 at mem 0.88; pack fix 78 → 0.6 ms (+23.8%); PP4 + DCP4 best C72 31,128 vs PP4 + DPA4 34,288, then 40,780 with KF | **DCP abandoned for DPA4**; `yihou/glm52.dcp4-pd.*`, `dcp4-decode-gmu`, `dcpx-pack-fix-best`, `ppdc-pp4-dcp4`, `ppda-pp4-dpa4-kf` |
| Router decode-request-weight 1M (PR #213) at 4+8 C88 | +6.9% throughput, interactivity p90 +41% | adopted (weight later refit to 400k) |
| **PR #210 first baseline** (10-23) | 2P C176 38,392 @ 43.2; 4+4 C80 37,310 @ 44.3; 4+4 C64 32,532 @ 48.6; 1P1D C88 31,088 @ 71.7 / C64 28,981 @ 86.0 / C48 22,331 @ 103.9 / C32 16,309 @ 111.7 | `llying/2p1d-v0522-20261020/config/pr210-body.md` |
| Prefill custom AR | about +0.2% at 4+4 C80 | prefill keeps `--disable-custom-all-reduce` (QuickReduce vs RCCL deadlock under per-rank sizes); `llying/prefill-car-20261023` |
| `--pp-async-batch-depth 1` | +8.5% prefill capacity; 4+8 C112 +7.2% | adopted, but it garbles long contexts until pp-chunk-wait; same |
| Layer split 19/19/20/20 | −1.0% | rejected |
| aiter DSA prefill backend | OOM / NaN / wrong above a 2 GB pool | rejected |

### 10-23 to 10-28: yihou "llrepro" 4+4 line (cross-node, 3600 s, A1, C80 unless noted)

Source dirs: `yihou/glm52.llrepro-*`.

| run | change | result | verdict |
|---|---|---|---|
| llr1 | reproduce | 37,392 | — |
| llr3 | index_share true | 37,743 (+0.9%) | kept |
| llr5 | **KF decode kernels** | **40,777 (+8.0%)**, step 70.1 → 55.3 ms | kept |
| llr6 | decode custom AR | +0.4% | kept (correctness issue later) |
| llr7 | `TOPK_V2=false` (KF top-k engages) | 41,679 (+1.8%) | kept |
| llr9c | 11 graph sizes | step +9.6 ms (padding) | rejected |
| llr11 | prefill `--pp-async-batch-depth 1` | 42,506 (+2.5%) | kept |
| llr12 | decode radix + decode affinity | 40,814 (DP-rank imbalance) | rejected |
| llr13 / llr14 | stream-interval 30 / CLIP 8 | neutral | kept |
| llr15 | async depth 2 | rejected | — |
| llr16 | HiCache io `direct` | prefill 0.21 batch/s | rejected |
| llr21/22 | prefill `SGLANG_PP_COMM_OVERLAP=1` | mean 43,399 (+1.7%) | kept, but the main garbling cause until pp-chunk-wait |
| llr23 | C88 | 44,233 | decode KV saturating |
| llr24 | C96 | 44,432 | decode-bound |
| llr26 | FP8 draft MoE (PTPC) | +1.4% | kept; **it was actually broken (acceptance 1.2) until the #45800 backport** |
| llr27 | **MTP K3 (sim 2.99)** | **46,565 (+4.8%)**, step 55.3 → 44.6 ms | kept |
| llr28 | ATOM PR #209 MLA BMM configs | 44,847 | neutral (later re-tuned: TP4 absorb −0.95 ms/step) |
| llr32/35 | aiter BF16 GEMM retune CSVs | about +0.9% each, step −1.2 ms | kept (these are the kit CSVs) |
| llr33 | decode mem 0.95 | 47,957 | kept |
| llr34 | MXFP4 draft | neutral | — |
| llr37 | **C104** | **48,713** (mean of 3 replicates 48,204) | peak; C112 45,668 |
| llr38 | prefill chunk 16384 | 46,862 | rejected |
| llr40 | `--enable-dp-lm-head` | 46,898 | rejected |
| llr42 | KF gfx950 fused indexer | 47,674 | not kept |
| llr50 / llr52 | QuickReduce INT4; DP-controller blocking poll | neutral | — |
| llr44–48 | **garble-free** (PP comm overlap off, AR off) | C104 41,457–42,186 (unstable); best C88 44,245 | prefill-bound |

### 10-27 to 11-03: llying prefill-opt and correctness on yihou's llr35 stack (C104, K3)

Source: `llying/prefill-opt-20261027/README.zh-CN.md` unless noted.

| item | result | verdict |
|---|---|---|
| v3 `pp-chunk-wait` | fixes long-context garbling with async + PP comm overlap; perf unchanged at 48,360 | adopted (kit patch) |
| E1 evict-headroom 512K | 49,807 / 49,631 (+2.8%) | adopted |
| HiCache 500 GB + E1 | 50,574 | over the InferenceX DRAM budget, not used |
| E2 remove HiCache write fence | gated first; not adopted | — |
| E3 batched eviction write-back | garbles (12 vs 4 in the restricted-pool gate) | withdrawn |
| E4 early-send off | −0.9% | rejected |
| E6 async depth 2 | −2.9% | rejected |
| E7 / E7d PP receive on its own stream (± `record_stream`) | −12.7% / −10.5%; removed "bad starts" in some gates | rejected |
| `GPU_MAX_HW_QUEUES=8` | stopped: no supporting evidence | — |
| E8 evict when the pipeline is idle | withdrawn | — |
| **E10 backup quota 16** | **51,374 (+3.3%)** | adopted |
| E9 background pre-write-back (v5) | eviction time −80%, TTFT −14%, throughput +0.7% (noise) | paused; never rebuilt |
| E11-old: prefill KV events off | predicted +0.65–0.95%; below the 1% bar | not run |
| Prefill BF16 GEMM tuning | same kernel family as default; < 1 ms per stage-step (< 0.3%) | not done (`prefill-opt/gemm-tune`) |
| Sparse MLA > 2 GB bucketing (Triton) | about 6% faster in microbench | not integrated |
| Decode `ROCM700A=0` (E11, MoE combine via aiter reduce-scatter) | garbled (probe 0.670) | blocked until 11-03 |
| Decode CAR off | 50,670 (−1.4%) | fallback only |
| Pareto with E10: C104 51,374 @ 56.1; C88 48,532 @ 58.6; C72 43,627 @ 62.6 | — | — |
| **Graph-variant root cause (11-03).** Each DP rank chose the dense or sparse decode graph and verify graph from its own batch; aiter collectives register buffers per graph, so peers read mismatched buffers. Generic fix = sglang#48302. | E10 + fix 51,477 (+1.3%); **E11 + fix 53,609 (+5.5%)**; 0 garbled in 1,000+ probes | adopted. The 11-18 A/B on main: main 0.854 / 0.900 GSM8K with 271 garbled across 6 runs vs PR 0.978 with 0 garbled; +1.9% output throughput (`llying/sglang-48302-review-20261111/AB-MAIN-VS-PR-20261118.zh-CN.md`) |

### 11-03 to 11-13: AUS validation, packaging (PR #235) and kernels

Source: `llying/dp-graph-variant-fix-aus-20261103/`.

| item | result | verdict |
|---|---|---|
| Real acceptance 1.2 traced to the FP8 draft MoE (Quark exclusion bug); #45800 backport | acceptance 3.60; **53,666** (+1.6% vs BF16 draft 52,830) | adopted (not InferenceX-legal) |
| DP balance weight 1M at C104 | 53,107 (−0.9%), interactivity p90 +7.7%, TTFT p90 +39% | weight refit → 400k |
| DP balance 400k, one node, C104 | 52,813 vs 53,209 (−0.7%); interactivity p90 +6.6%; TTFT p90 +29% | used for the Pareto (moves points up and right) |
| C112 | 52,478 (−2.2%) | C104 stays the peak |
| 2P1D (2 × PP4 + TP8/DP8), C208 | 54,094 @ 65.7 (+0.8% / GPU vs 4+4); prefill-bound (queued 92%) | Pareto point |
| hrrn prefill scheduling (2P1D) | 51,804 (−4%); fixes > 128K starvation (p99 1,017 → 302 s) but doubles short-request TTFT | rejected |
| **1P(PP8) + 1D(TP8), C208** | **56,593 @ 86.0 / 70.9** (16 GPUs; best SGLang throughput) | prefill-bound (long-context stage 140 → 310 ms; queue 52.6) |
| 1P2D (12 GPUs) | C96 38,094 @ 84.3, C128 37,999 @ 78.2 | single PP4 prefill-bound; not on the frontier |
| Dense-layer online FP8 (both legs / prefill only) | 53,176 / 52,992 vs 53,209; FP8 GEMM at small M only about 1.8 TB/s vs 3.3 BF16; activation quant +1.08 ms; decode step +0.4 ms | no gain; never tested on prefill-bound PP8 |
| aiter per-token draft MoE kernel | ±0.2% | no |
| `MC_DISABLE_HIP=1` (one node) | 40,807 → 53,209 (+30%) | adopted |
| MLA absorb BMM retune | TP4 3.09 → 2.14 ms/step; gate passed | ready; **not in the PR #235 kit** |
| TP8 MoE tuning row (M 576–832) | −12% per call; PP8 throughput flat (56,595), interactivity +10% | TP8 only |
| indexer fused2 K3 grouping (4 / 32 groups) | −6..−27 µs per call; TP4 about −0.2..−0.4 ms/step | experimental |
| aiter **MegaMoeTP** (AG + MoE + RS in one kernel) | TP4 untuned 49,016 vs 49,242 (no gain); TP8 tuned: same-node throughput +0.4%, interactivity slow tail +7.7%; slower at batch ≤ 10 | not adopted (overlay only) |
| EP8 MoE layout on TP8 | net about 2 µs/layer | rejected |
| KV cap < 2 GiB/layer for KF sparse MLA (TP8) | about −1.2 ms/step, −9% KV | undecided |
| AKLR ready-made o_proj / qkv_a kernels | no gain; wrong past the CI point | rejected |
| Prefill profile for PP8 long context | **never done** (`PLAN-REVIEW-20261112.zh-CN.md` §1) | open |

### After 11-13

- **Crusoe reproduction** (`llying/pd-repro-crusoe-20261116`): P4D4 C104 53,351 (AUS 53,209); P8D8 C208 54,468.
  - Needed: GEM-backed KV (the 6.19 driver double-counts pinned KFD VRAM), no host libionic injection, and a GEM device-id fix.
- **Stock image, no patches** (`llying/inferencex-4629-nopatch-20261113`): InferenceX #4629 4+4 C80 at 1200 s on `v0.5.23-rocm720-20261117` gave 33,231, matching v0.5.22 with patches. A rocm10 image was −10% (Triton 3.8 VGPR spills in sparse MLA).
- **Which PR #235 features run on the stock image** (`llying/inferencex-5138-infera235-features-20261119`):
  - Weight 400k: +2.2% at d4 C64.
  - K3: no gain on d4 (C64 +1.2%, C80 −0.1%).
  - Mem 0.95 not testable there.
- From 11-14 to 12-02 the branch is mostly upstream PR shepherding (sglang#48302, #48042, #48047, #45483/#45484, #47897, Mooncake #4540/#4541, 6.19 GEM work). **No new SGLang throughput record after 56,593 (PP8) / 53,666 (4+4).**

### Abandoned or failed, by theme

- **DCP (decode context parallel).** −17% on 4+4 C80. Step about 30% slower at equal load; index-K replicated (about 6% less KV, about 17 GiB); allocator blow-ups at mem > 0.85; DP2 × DCP2 garbles. Best PP4 + DCP4 31,128 vs PP4 + DPA4 34,288 (no KF) / 40,780 (KF). ATOM uses TP4 + DCP4 with sharded index-K; our overlay never did.
- **OffloaderV2.** It helped the TP4 prefill (+3–6% at C48) and hurt on PP4 (−19%).
- **EP / mori.** No mori or EP-a2a SGLang run was found in either user's dirs; every recipe is EP1. The only EP data is the TP8 EP8 MoE microbench (−2 µs/layer, rejected). `yihou/yihou-expert8-pd` is a synthetic 8-expert memory experiment, not EP.
- **2P1D / 3P1D / P8D4 / 1P2D.** 3P1D (TP4 prefills) peaked at 31,829 with K5 on the old stack. 2P1D is about equal per GPU to 4+4 (54,094 vs 53,666) and prefill-bound. P8D4 was −14.5%. 1P2D is prefill-bound. PP8 + TP8 (16 GPUs) is the best at 56,593.
- **TP8 decode.**
  - On 4+4-class loads its step is equal to TP4 at equal per-rank load (v0.5.22).
  - In 2P1D/PP8 it is 3 ms faster at the same busiest-rank load, but MoE does not get KF: about 5.6 ms/step headroom, MoE at 4.18 TB/s (52%) vs 5.81 TB/s on TP4.
  - Its fit intercept is 17.8 ms against a 13.6 ms floor.
- **HiCache policies.**
  - write_back beats write_through (+19.3% on 2P1D); `write_through_selective` −4.8%; `io direct` collapses.
  - 500 GB +1.7% but over budget; 50 GB −9.1%.
  - Decode-side HiCache −4.5%.
  - On SGLang main after #46930, the min-evict headroom is neutral and 512K is −4% (`llying/hicache-min-evict-ab-20261111`). Main's staged ROCm write-back may also lose part of E10 (estimated −2%, not measured; `llying/todo.md`).
- **MTP K.** K3 for C ≥ 88–104, K5 for C ≤ 64 (forced-acceptance scoring). K5 at C88 OOMs at mem 0.95. Real acceptance favors K5 (3.92 vs 3.24 on real coding).
- **index_share.** Faults until idlefix (sglang#45483); after that roughly neutral to +0.9%. Kept true as the checkpoint default.
- **FP8 draft.** Broken (acceptance 1.2) until the #45800 backport; then +1.6%. Not InferenceX-legal.
- **Garbled output history.**
  - 09-18: decode custom AR in TP4/DP4.
  - 10-19: mixed DPA + graph + custom AR.
  - 10-23: aiter AR registering graph-pool tensors; copy-in fix.
  - 10-27: PP comm overlap + async without pp-chunk-wait.
  - 10-28: "bad starts" correlated with custom AR.
  - 11-03: per-rank dense/sparse graph variants. This is the final root cause of the E11 / CAR garbling, fixed by sglang#48302.
  - Remaining wrong answers were shown to be the model's own: stock SGLang 0.966–0.973 on the same probe (`RESULT.zh-CN.md` §2).

### Known open problems and limitations (as of the last docs)

1. Only forced-acceptance throughput was ever measured. No real-acceptance AgentX score exists for any top stack.
2. Not InferenceX-submittable as is: FP8 draft (Check 13), KF overlay (no MoE upstream PR), whole-file patches, GEMM CSVs. sglang#48302, #48047, #48042 and #45524 are open; #48302 was approved 11-19.
3. KF top-k has an 8,192-candidate cap with no overflow fallback (§1.8).
4. KF MoE covers TP4 only; TP8 falls back to aiter.
5. PP8 long-context prefill (stage 140 → 310 ms at about 250K cached tokens per batch) is the throughput limiter for 16-GPU shapes. It was never profiled; the candidates are indexer, top-k, sparse attention and HiCache load.
6. The decode KV pool is the concurrency cap. It is pre-allocated at handshake for whole-context requests still queued in the prefill.
7. Rare prefill GPU memory-access fault at address 0xfffffffff000 (README note 9; open).
8. Node-pair variance of 3–4% in prefill chunk time, unexplained.
9. K5 OOMs above C64 at mem 0.95.
10. The 6.19 driver double-counts pinned VRAM; the workaround is GEM-backed KV.

---

## 4. Scheduler / CPU overhead, DP balance, graph padding, overlap, MTP acceptance

- **Overlap scheduling.**
  - The prefill must run `--disable-overlap-schedule` with PP. Its substitute is `--pp-async-batch-depth 1` (+8.5% prefill capacity) plus `SGLANG_PP_COMM_OVERLAP=1` (+1.7%), which needed the pp-chunk-wait patch for correctness. Depth 2 was −2.9%.
  - The decode runs the default overlap scheduler. Under it the scheduler thread waits on the forward stream in `resolve_seq_lens_cpu`, so the step equals the GPU timeline (`llying/decode-kv-aware-mtp-radix-20260924/analysis/PERF-AB.zh-CN.md`). No on/off A/B on the PD decode was found.
- **Scheduler / CPU.**
  - Prefill (before E1/E10): GPU 54% busy and scheduler-thread bound. `get_new_batch_prefill` took 45% of wall time (evict 5.4 s / 30 steps); PP `recv_tensor_dict` 14%; `run_batch` 14% (`prefill-opt`, section "10-27 晚").
  - Prefill PP0 has an extra roughly 90–132 ms per eviction from KV-events `record_store` hashing.
  - Prefill PP stages were idle 26–29% in 88–101 ms CPU handshake gaps (yihou llr7r).
  - Decode: GPU idle 0.5–0.8 ms/step after the fix, mostly the gloo `exchange_sync_rows` DP gather. CPU waits on the GPU about 32 ms/step (TP8).
  - Decode TokenizerManager saturation was fixed with 4 workers. The DP-controller busy-poll uses a whole core (neutral to change).
- **DP attention balance.**
  - The step is set by the busiest rank (correlation 0.943).
  - Busiest/mean ratio: 1.28–1.31 at TP4 C104; 1.43 at TP8 2P1D; 1.64 at PP8 TP8. Real rows / padded rows: 0.73–0.75 at TP4, 0.58 at PP8.
  - Router request-count weight: 400k at 4+4. 1M was fit on 1P1D C88 (1 request ≈ 1.05M tokens) and is too large for 4+4.
  - Balancing helps interactivity (+5–10% at p90, up to +41–43% on 1P1D/4+8) but costs TTFT, because requests land on ranks with less KV headroom (prealloc wait 3.1 → 6.1).
  - Session affinity concentrates long sessions on single ranks.
  - Decode KV imbalance was not the issue: total capacity was (when someone waited, another rank had ≥ 10 points more free space only 23% of the time).
- **CUDA-graph padding.**
  - Graph batch = busiest rank, rounded up to a capture bucket (TP8: 1–8, then 10–32 in steps of 2).
  - Fewer buckets (11 sizes) cost +9.6 ms/step.
  - Padded rows run MoE fully; kernel-level pad skipping was proposed, not done.
  - KF kernels have shape gates (48 rows for the fused indexer, 6-row grouping for K5, M ≤ 455 for MoE) that fall in the middle of the K3/TP8 range.
- **MTP acceptance.** See §2.3:
  - Forced 2.99 (K3) vs real 3.6 for the final recipe.
  - The broken FP8 draft gave 1.13–1.35.
  - Real acceptance on synthetic AgentX-like prompts is lower (K3 2.61 greedy).
  - InferenceX scores K at golden values (2.99 / 3.33 / 3.61), so draft quality does not enter the score.

---

## 5. Pointers for the vLLM comparison (facts only)

- **Comparable SGLang numbers.**
  - 4+4 (8 GPUs): 53,460 @ 65.4 (one node, PR #235) and 53,666 @ 61.9 (two nodes).
  - 16 GPUs: 56,593 @ 70.9.
  - Garble-free, no FP8 draft: 52,830 at 4+4.
  - Stock image, no patches, 4+4 C80 at 1200 s: 33,231.
- **Projected headroom documented on the SGLang side** (`best-4p4` §4.2, `RESULT` §5.1).
  - At most about +4–8% for 4+4, i.e. 53.5–55.5K.
  - The decode fixed part is already at the TP4 weight-bandwidth floor. Further gains need fewer bytes (dense FP8: no gain as implemented) or different parallelism.
- **External points cited in the docs.**

| system | point | source |
|---|---|---|
| ATOM 4P4D (PR #209) | C112 48,560 @ 42.1 | — |
| GB300 Dynamo + SGLang | 63,647 @ 89.4 (3P1D C264, 20 GPUs) | — |
| B300 aggregated | 42,047 at C48 | — |

  No vLLM numbers appear in any of these SGLang dirs.
