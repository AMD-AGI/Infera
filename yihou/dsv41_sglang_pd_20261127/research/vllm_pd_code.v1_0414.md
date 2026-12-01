# Lens b — vLLM PD code path as llying runs it, and the SGLang 6be0d75 gap list

Written 2026-11-27 (subagent, read-only; no GPU, no containers). Evidence tags: **[FH]** = read in code / data file / log at the
pointer given; **[2H]** = second-hand or inferred. Open questions are left open with the measurement that would close them.

Pointer prefixes:
- `V/` = vLLM **0.34.0rc1.dev897+g9c1d45c21** as installed in the base image (`_version.py`), streamed to
  `yihou/dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/vllm/`. This is the exact vLLM of llying's
  image minus the Infera image patches (PATCHES.md #6 #7 #9 are applied at image build; e.g. `V/.../mooncake_connector.py:1358`
  still shows the unpatched `FINISHED_LENGTH_CAPPED` test). `source/vllm` (main 7a62ca06) was NOT used for line numbers.
- `IR/` = Infera Rust router `rust/router/src/` (repo HEAD; `git diff 054985cc1 HEAD -- rust infera` empty per runbook §1.2).
- `KIT/` = `examples/vllm_1p1d_dsv41_flash/`; `PATCHES` = `KIT/PATCHES.md`.
- `LY/` = `llying/vllm-1p1d-dsv41-crusoe-20261123/`; `R5/` = `LY/raw/pd1p1d-c640-r4-a4w4p-1124T0023/` (486,737 tok/s/GPU run).
- `SG/` = SGLang 6be0d75ae (2026-11-11). Files in `yihou/dsv41_vllm_pd_20261119/source/sglang_6be0d75/` plus files fetched at that
  exact SHA with `gh api .../contents?ref=6be0d75ae0606993...` into `yihou/dsv41_sglang_pd_20261127/debug/sgl6be0d75/`.
- `S3A10/` = our SGLang PD-A raw logs `yihou/dsv41_sglang_pd_20261127/debug/raw/openai/s3a10-p4d4-c256/`;
  `S2/` = colocated #5034 repro `.../debug/raw/crusoe/runs/s2-sgl-tp4dpa4ep4-c256/`.

---

## 0. Headline (read first)

1. **Prefill decoder SWA bounded replay is ON in llying's vLLM prefill and OFF in our SGLang PD prefill.** [FH] R5 prefill.log:
   `Decoder SWA bounded replay: in eager prefill steps, layer 20 writes its KV for every token, and the rest of it and layers
   21-39 run on each request's last 128 tokens only` (vLLM default `swa_bounded_replay=True`, `V/config/cache.py:381-386`).
   SGLang resolves `enable_decoder_swa_bounded_replay` to False whenever `disaggregation_mode != null` on ROCm
   (`SG/arg_groups/deepseek_v4_hook.py:503-519`, comment "PD on ROCm has not been run with it"); our PD prefill logged
   `'enable_decoder_swa_bounded_replay': False` (S3A10/p0/server.log server_args) while the colocated #5034 repro logged `True`
   (S2/server.log). How much prefill time this costs SGLang PD is **not measured** (A/B below).
2. **Prefill MoE A4W4.** [FH] vLLM forces MXFP4 activations for DSv4.1 MoE via `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`
   (`V/model_executor/layers/fused_moe/config.py:1331-1334,1449-1475`, needs aiter `fused_moe(quant_dtype_a=...)`). llying's
   arm change base->R4 (+a4w4 on P) went 463,531 -> 486,737 at c640 [FH LY/summary.txt; other knobs also differ: GMU 0.9->0.95,
   D prefill-schedule-interval 11->2, so the +5.0% is not attributable to a4w4 alone]. In SG the aiter MoE path sets
   `quant_dtype_a` only to fp8 (A8W4) (`SG/layers/moe/moe_runner/aiter.py:316-327`); A4W4 exists only for the `situ`
   activation via `AITER_SITUV2_A4W4` (`SG/layers/quantization/mxfp4.py:151-161`). No DSv4.1 A4W4 switch found in the files read.
3. **Serial dispatch / late decode allocation.** [FH] llying's router posts the decode leg only after the prefill reply
   (`INFERA_VLLM_MOONCAKE_SERIAL=1`, `IR/disagg.rs:178-179,419-427,433-500`), so decode KV is reserved only for finished prefills.
   SGLang's default is `disaggregation_decode_allocation_policy=early` (decode pre-allocates on arrival, prefill waits in its
   bootstrap queue until decode has room); the equivalent `prefill_complete` exists (`SG/arg_groups/fields/disagg.py:59-64`)
   but is **Mooncake-only** (`SG/arg_groups/pd_disaggregation_hook.py:208-215`) — our PD-A ran MoRI (`S3A10` server_args
   `'disaggregation_transfer_backend': 'mori'`). Both our PD runs logged `'early'`.
4. **Decode concurrency per GPU.** [FH] vLLM D rank: running avg 209.7 / p50 225 / p90 254 per rank, KV use avg 0.60, 40.7M KV
   tokens/rank, FULL graphs to 1728 tokens (=288 req x 6), 99.7% of steps in a FULL graph (R5/analysis/compare.txt,
   steplog.txt, decode.log). Our SGLang D: `max_running_requests=64` per rank, `cuda-graph-max-bs-decode` = conc/4
   (`scripts/sgl/s3_pd_a_p4d4.sh`), `max_total_num_tokens=27,682,816`, swa_tokens 4.79M (S3A10/d0/server.log:717).
5. **Router: KV-event exact-prefix routing per DP rank + session affinity.** [FH] Infera router kv-aware cost
   `-w*hits + active_blocks + recent_missed_blocks` (`IR/policy.rs:331-336,700-760`), prefill weight 20 / decode 2,
   `--session-affinity prefill`; R5 router picks: GPU-cache hit ratio 0.822 by blocks over 63,070 prefill picks, mean
   1,029 blocks/request (computed from `R5/router_picks.csv.gz`). The Infera router already speaks the SGLang PD bootstrap protocol
   (`IR/disagg.rs:156-160`, `IR/protocol.rs:62-87`) and `infera/engine/sglang/worker.py:112-127,153-171` wires SGLang
   `--kv-events-config` and the bootstrap address into etcd. SGLang's own router has only text/approx policies
   (`cache_aware`, `consistent_hashing`, `prefix_hash`, `manual`; `SG/sgl-model-gateway/.../router_args.py:25-34`).

---

## 1. The request path in llying's R5 (what runs, where it is in code)

Topology [FH runbook §1.1, R5/*.cmd]: one node, P = DP2 x TP1 (GPUs 0,1), D = DP2 x TP1 (GPUs 2,3); MoE TP across the 2 DP ranks
(AllGather+ReduceScatter, no EP, `KIT/engine/leg.sh:50-51`); score denominator 4 GPUs.

### 1.1 Router (Infera Rust, `infera-router`, launched via `python3 -m infera.server --router-backend rust`)
| step | mechanism | pointer |
|---|---|---|
| render | DSv4.1 chat rendered byte-exact to vLLM's `deepseek_v41` tokenizer mode, tokenized, hashed into blocks | `IR/encoding_dsv41.rs`, PATCHES #12 (before fix: 19,526 picks, all `cache_hits=0`) |
| prefix index | per-worker, per-DP-rank block index fed by engine KV events over ZMQ (`--kv-event-transport zmq`) | `IR/kv_event.rs`, `IR/policy.rs:719-723` (`prefix_hits(worker, dp_rank, blocks)`) |
| P pick | cost `-w_p*hits + load`, `load = active_blocks + recent` (recent = decayed sum of MISSED blocks, decay 0.97/pick), tie -> least load; `w_p=20` | `IR/policy.rs:286-336,743-756`; router argv runbook §1.3 |
| session affinity | `--session-affinity prefill`: an `X-Session-ID` session stays on its last prefill target (TTL 3600 s, 65,536 bindings) | `IR/session_affinity.rs:1-60`, `IR/config.rs:64-71`; AgentX sends session id (`AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true`, R5 runtime.env) |
| D pick | decode registers as ONE worker (`INFERA_VLLM_DP_ENGINE_LB=1`), vLLM's DP balancer chooses the rank | `infera/engine/vllm/args.py:231-238`, PATCHES #4 |
| guard | prefill load released at prefill completion (`--pd-prefill-guard-release completion`) | `IR/disagg.rs:730-733` |
| dispatch | **serial**: POST prefill (`max_tokens=1`, `kv_transfer_params.do_remote_decode`), wait reply, then POST decode with `remote_bootstrap_addr`, `remote_engine_id=<id>_dp{room%dp}`, `transfer_id` | `IR/disagg.rs:433-500`, `IR/protocol.rs:161-205` |

### 1.2 Prefill (vLLM DP2 TP1, GPUs 0,1)
| knob / mechanism | value | pointer |
|---|---|---|
| chunk / step budget | `--max-num-batched-tokens 16384`; measured mean 11,894 tok/step, p50 16,384; 3.73 steps/s/rank, cadence p50 323 ms -> **~39.9k computed tok/s per rank** | R5/prefill.cmd; R5/analysis/steplog.txt |
| graphs | FULL_AND_PIECEWISE configured, but 10,521 of 12,069 real steps ran `NONE` (eager) per steplog; `VLLM_USE_BREAKABLE_CUDAGRAPH=1` | R5 prefill.log engine config; steplog.txt |
| decoder SWA bounded replay | ON: layers 21-39 (and most of 20) run on each request's last 128 tokens in eager prefill steps | R5 prefill.log (`model.py:744` line), `V/config/cache.py:381-386` |
| MoE | aiter fused MoE, MXFP4 weights, **A4W4** activations (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`) | `V/.../fused_moe/config.py:1449-1475` |
| attention | AITER Triton sparse MLA (`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`), `fp8_e4m3` KV, block 128, indexer `mxfp4` + `indexer_sparse_logits` | R5/prefill.cmd; PATCHES #8 (canonical KV keeps this kernel under a connector) |
| Engram | `--engram-config '{"cpu_offload":true}'` (tables in host memory) | R5/prefill.cmd; `V/config/engram.py:41` |
| spec | DSpark K=5, `rejection_sample_method: block` (prefill runs the drafter too) | R5/prefill.cmd |
| prefix cache | GPU APC (38,199,294 KV tokens/rank, GMU 0.95 with GEM allocator) + **UMBP** host tier 449 GB, one standalone server shared by both P ranks (`MultiConnector[Mooncake, UMBPStore]`) | R5 prefill.log; runbook §1.5; `V/.../umbp/scheduler.py:213,476-500` |
| scheduler stats | P running avg 3.4/rank, waiting avg 31.1 (r0) / 27.9 (r1); queue time mean 3.70 s p90 9.72 s; prefill time mean 0.76 s | R5/analysis/compare.txt |
| frontend | `VLLM_USE_RUST_FRONTEND=1` (log: "Launching Rust frontend ... vllm-rs frontend") | R5 prefill.log/decode.log |

### 1.3 KV transfer (Mooncake, `infera.engine.vllm.gem_mooncake.MooncakeConnector` = upstream + GEM mem pool + canonical KV)
- What: on `request_finished` of a prefill leg the scheduler keeps the blocks and queues a send (`V/.../mooncake_connector.py:1321-1377`);
  blocks are **clipped to the sliding window per KV group** before sending (`get_sw_clipped_blocks`, `:1089-1105`). [FH]
- When: decode admits the request, allocates blocks, `get_num_new_matched_tokens` returns the whole prompt as an async external load
  (`:1178-1217`), worker pulls via ZMQ to P's bootstrap/sender; P does `TransferOp.WRITE` into D's blocks (`:2302-2314`). Whole
  request at once after prefill finishes (not per chunk / not per layer). [FH]
- How: RDMA on one NIC (`ionic_2`) for all 4 GPUs, `MC_DISABLE_HIP=1` (no same-node IPC), 10 sender workers, notify QPs off.
  [FH R5/prefill.cmd, runbook §1.1]
- Cost measured: P `vllm:mooncake_xfer_time_seconds` n=24,696 mean 28 ms p50 21 ms p90 63 ms; D `request_queue_time` mean 0.45 s,
  D `request_prefill_time` (= KV arrival on D) mean 0.196 s p90 0.27 s. [FH R5/analysis/compare.txt]. Why n=24,696 < 55,981
  requests is not established (open).

### 1.4 Decode (vLLM DP2 TP1, GPUs 2,3)
| knob / mechanism | value | pointer |
|---|---|---|
| KV capacity | 40,722,895 tokens/rank (GMU 0.95, GEM BOs) ; KV use avg 0.60 p90 0.72 | R5 decode.log; compare.txt |
| max running | not set -> default `max_num_seqs` 1024 on >=160 GiB devices (`V/engine/arg_utils.py:3016-3024`); observed Rust-frontend "Reqs Running" max 543 (both ranks) | decode.log |
| graphs | `cudagraph_mode FULL_DECODE_ONLY`, `max_cudagraph_capture_size 1728`; 40,484/40,596 real steps FULL | R5/decode.cmd, steplog.txt |
| step cost | decode-only steps `dt = 19.4 ms + 0.361 ms x reqs` (mean 182 reqs, 84.9 ms); 11.35 steps/s/rank; 1,136 tok/step | steplog.txt |
| admission cadence | `--prefill-schedule-interval 2`: new (KV-arrived) requests admitted only on every 2nd step, aligned across DP ranks | `V/v1/engine/core.py:702-706, 2756-2763` |
| DP balance | score `max(client_count*inflight, waiting+running) + waiting*6*max(0,kv_usage-0.5)` | `V/v1/engine/core_client.py:1838-1870` |
| spec | DSpark K=5, `rejection_sample_method: synthetic`, AL 3.51 | R5/decode.cmd; `V/config/speculative.py:121,673,733` |
| no prefix cache | `--no-enable-prefix-caching` | R5/decode.cmd |

### 1.5 Where the 640 lanes are (Little's law, R5 scored window) [FH compare.txt]
D running 209.7+209.1 = **419** (65% of 640); D waiting 7.6; P running 6.8; P waiting 59. The rest (~148) are in client idle gaps
(trace idle cap 10 s), router, and transfer. Client TTFT p50 3.40 s; ITL p50 29.2 ms; per-request latency p50 17.2 s.

---

## 2. Gap list: mechanism -> SGLang 6be0d75 equivalent

Status: **=** equivalent exists and our PD-A uses it; **~** exists but off/different in our PD-A; **x** not found in files read.

| # | vLLM/Infera mechanism (pointer) | SGLang 6be0d75 (pointer) | status / note |
|---|---|---|---|
| G1 | Prefill decoder SWA bounded replay ON (`V/config/cache.py:381`; R5 prefill.log) | `--enable-decoder-swa-bounded-replay` exists; auto-resolves False for PD on ROCm (`SG/arg_groups/deepseek_v4_hook.py:494-519`); validator accepts explicit True if no incompatible feature (`:494-501`) | **~** our P False (S3A10), colocated True (S2). Correctness on ROCm PD untested upstream. |
| G2 | Prefill MoE A4W4 (`V/.../fused_moe/config.py:1449-1475`) | aiter runner: `quant_dtype_a=fp8` only for A8W4 interleaved (`SG/layers/moe/moe_runner/aiter.py:316-327`); A4W4 only for `situ` (`SG/layers/quantization/mxfp4.py:151-161`) | **x** for DSv4.1 swiglu (files read). Needs a port. |
| G3 | Serial dispatch, decode reserves KV only after prefill reply (`IR/disagg.rs:419-500`, PATCHES #11) | `--disaggregation-decode-allocation-policy prefill_complete` (`SG/arg_groups/fields/disagg.py:59-64`; prefill side `SG/disaggregation/prefill.py:583-584,1252-1255`; decode `decode.py:1415`) | **~** Mooncake-only (`pd_disaggregation_hook.py:208-215`); also excludes staging buffers, decode HiCache, Rust bootstrap (`:216-247`). PD-A used MoRI + `early`. |
| G4 | Whole-request KV push after prefill, SW-clipped blocks (`V/.../mooncake_connector.py:1089-1105,1321-1377`) | per-chunk `send_kv_chunk` during prefill, last chunk at end (`SG/disaggregation/prefill.py:1257,1304,1391,1659-1684`); SWA tail prealloc on decode (`decode.py:603-630`) | **~** different design; cost on SGLang side not measured (see §4 metrics). |
| G5 | KV-event exact-prefix routing per DP rank, w_p 20, session affinity prefill (`IR/policy.rs:331-336`, `IR/session_affinity.rs`) | sglang-router `cache_aware` (approximate, text) + `--dp-aware`; PD-A: `--prefill-policy cache_aware --decode-policy round_robin` (`scripts/sgl/s3_pd_lib.sh:150-152`). SGLang emits KV events (`--kv-events-config`, `SG/arg_groups/fields/observability.py:148-154`) | **~** Infera router + `infera.engine.sglang` already support SGLang PD bootstrap + KV events (`IR/disagg.rs:156-160`, `IR/protocol.rs:62-87`, `infera/engine/sglang/worker.py:112-171`). Render parity for DSv4.1 + `SGLANG_DEFAULT_THINKING=1`/effort=high unverified (router gauge `infera_router_render_parity`). |
| G6 | Decode KV-pressure-aware DP balancer (`V/v1/engine/core_client.py:1838-1870`) | DP controller methods `round_robin / follow_bootstrap_room / total_requests / total_tokens` (`SG/managers/data_parallel_controller.py:104-151,868-907`); PD-A uses `follow_bootstrap_room` (rank = room % dp) | **~** no KV-pressure term; with an external router the rank can be routed explicitly (`maybe_external_dp_rank_routing`, `:850-866`). |
| G7 | Decode max running ~1024/rank default, observed ~210-272/rank; FULL graphs to 288 req | `--max-running-requests` (DSv4 default 256, `deepseek_v4_hook.py:221-228`), `--cuda-graph-max-bs-decode` | **~** PD-A: 64/rank and graph bs = conc/4. Only 17.5/rank were running (task brief), so the cap is not shown to bind; lane location in SGLang is the open question (§4). |
| G8 | Decode admission every 2nd step (`--prefill-schedule-interval 2`, `V/v1/engine/core.py:2756-2763`) | `--prefill-decode-interval` (+`_min_bs`) (`SG/arg_groups/fields/schedule.py:56-70`); `--disaggregation-decode-polling-interval` (`fields/disagg.py:117-120`) | **~** whether `prefill-decode-interval` gates admission of transferred requests on a PD decode server: not read (open). |
| G9 | KV capacity: GMU 0.95 + GEM allocator; D 40.7M tok/rank, P 38.2M tok/rank | `--mem-fraction-static 0.85`; S3A10 D `max_total_num_tokens=27,682,816`, swa_tokens 4,793,088; P 27,209,472 / 4,826,112 | **~** whether the SGLang number is per rank or per engine, and whether the SWA pool (`swa_prefix_tails`, `fields/schedule.py:168-181`) binds, not established. |
| G10 | Prefill host KV tier UMBP 449 GB shared by both P ranks; R5 router GPU-hit 0.822, server prefix-hit ~0.98 (KIT README) | HiCache L2 (`--enable-hierarchical-cache`, `fields/memory.py:100-115`); PD prefill allowed (`pd_disaggregation_hook.py:236-243` only restricts it under `prefill_complete`); cookbook: "not validated on ROCm for this model" (research/sglang.md:42,362) | **~** off in PD-A (`'enable_hierarchical_cache': False`). Need the cache-hit split in SGLang PD before deciding. |
| G11 | DSpark K=5 synthetic AL 3.51 on D, block on P | `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`, `SGLANG_SIMULATE_ACC_LEN=3.51` on both roles (`s3_pd_lib.sh:83-98`) | **=** (S3A10 d0 logs accept len 3.52-3.62). |
| G12 | Engram host tables (`cpu_offload`) | `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, layout shared (`s3_pd_lib.sh:72`) | **=** |
| G13 | fp8_e4m3 KV + AITER sparse MLA + mxfp4 indexer sparse logits | fp8_e4m3 forced for DSv4 (S3A10 log "Setting KV cache dtype to fp8_e4m3"); `SGLANG_HIP_FP4_INDEXER_ROWGROUP=1`, `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL` | **= / [2H]** kernel parity not compared. |
| G14 | Rust HTTP frontend (`VLLM_USE_RUST_FRONTEND=1`) | `SGLANG_RUST_SERVER` exists (named in `pd_disaggregation_hook.py:246`); PD-A uses Python server + `--tokenizer-worker-num 2` | **~** effect unknown. |
| G15 | Parallel shape: P DP2 TP1 MoE-TP2 on 2 GPUs, D same; 1:1 GPUs | PD-A: P TP4 DPA4 EP4 (4 GPUs) + D TP4 DPA4 EP4 (4 GPUs) | **~** a DPA2/MoE-TP2 SGLang shape per role was not tried. |
| G16 | Prefill chunk 16384, P running ~3/rank | `--chunked-prefill-size` 16384 in S3A10 (script default 65536), `--schedule-policy shortest-prefill-first`, `--max-running-requests 256` | **=** chunk size; scheduling policy differs (vLLM FCFS + router affinity). |

---

## 3. Candidate levers for SGLang PD (from this lens)

Ordered by how directly the evidence points at them; none has a measured SGLang effect yet.
1. **G1**: `--enable-decoder-swa-bounded-replay` on the PD prefill (and decide for D). A/B at fixed everything else on a FAST-1200
   screen; watch P computed tok/s per rank (sum of `#new-token` over time, S3A10 style) and correctness (smoke + a needle).
2. **G3 + transport**: Mooncake backend + `--disaggregation-decode-allocation-policy prefill_complete` on both roles (the SGLang
   analogue of llying's serial dispatch). Measure `sglang:num_prefill_bootstrap_queue_reqs`, `num_decode_prealloc_queue_reqs`,
   `num_decode_transfer_queue_reqs` before/after.
3. **G5**: Infera Rust router (kv-aware, `--kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 --session-affinity prefill`)
   in front of SGLang engines launched through `infera.engine.sglang` with KV events. Check prefill-pick `cache_hits` on a two-turn
   probe first (PATCHES #12 lesson).
4. **G2**: port DSv4.1 A4W4 prefill MoE (aiter `fused_moe(quant_dtype_a=fp4x2)`) into SGLang's aiter runner; op-level A/B first.
5. **G7/G9/G15**: decode at llying's density: fewer D GPUs per lane (e.g. P4 + D2, or DPA2 shapes), `--max-running-requests` and
   graph bs per rank sized to ~200-290, `--mem-fraction-static` up; only after the P side stops being the queue.
6. **G10**: prefill HiCache L2 (host DRAM) if the SGLang P cache-hit split shows GPU-cache misses that a host tier would serve.

---

## 4. Time-split / queue statistics available on each side

vLLM (as captured in R5):
- Prometheus per engine/DP rank (`compare.txt` lists what was scraped): gauges `vllm:num_requests_running`, `num_requests_waiting`,
  `kv_cache_usage_perc`; histograms `request_queue_time_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`,
  `time_to_first_token_seconds`, `inter_token_latency_seconds`, `e2e_request_latency_seconds`, `request_render_duration_seconds`,
  `mooncake_xfer_time_seconds` (P). Router: `infera_request_duration_seconds`, `infera_time_to_first_token_seconds`,
  `infera_request_inflight`; router pick log `router_picks.csv` (`time,role,picked,cache_hits,request_blocks,active_blocks`).
- Per-step recorder `LY/instr/vpd_steplog.py` (one CSV row per `execute_model`): `wall, dt_ms, cpu_ms, rank, dummy, reqs, toks,
  maxq, n_dec, n_small, n_big, big_toks, n_new, n_new_small, new_big_toks, n_preempted, mode, desc_toks, desc_reqs, uniform,
  ctx_sum, ctx_max` + memory lines (`LY/instr/vpd_steplog.py:1-20,69-75`).
- Rust frontend 10 s log line: prompt/generation tput, Reqs Running/Waiting, KV used, prefix and external prefix hit rate.

SGLang 6be0d75 (names read from S2 `metrics_after_0.txt` and `SG/observability/req_time_stats.py`):
- Queues: `sglang:num_running_reqs`, `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_prefill_inflight_queue_reqs`,
  `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`, `num_retracted_reqs`, `num_paused_reqs`,
  `pending_prealloc_token_usage`, `prealloc_full_token_usage`, `prealloc_swa_token_usage`.
- Capacity: `token_usage`, `full_token_usage`, `swa_token_usage`, `window_token_usage`, `max_total_num_tokens(_swa/_window)`,
  `kv_used/available/evictable_tokens`, `cache_hit_rate`, `cached_tokens_total`, `uncached_prompt_tokens_histogram`.
- Time: `per_stage_req_latency_seconds{stage}` with stages incl. `prefill_waiting, prefill_bootstrap, prefill_forward,
  chunked_prefill, prefill_transfer_kv_cache, decode_prepare, decode_bootstrap, decode_waiting, decode_transferred,
  decode_forward, spec_draft, spec_verify` (`req_time_stats.py:155-280`); `queue_time_seconds`, `time_to_first_token_seconds`,
  `inter_token_latency_seconds`; `scheduler_stage_seconds_total{stage,forward_overlap}`, `scheduler_idle_seconds_total`
  (`metrics_reporter.py:1420-1432`); `dp_attention_sync_wait_seconds`, `dp_attention_token_imbalance_ratio`, `fwd_occupancy`.
- Decode log line: `#running-req, full/window token usage, accept len, pre-allocated usage, #prealloc-req, #transfer-req,
  #retracted-req` (`metrics_reporter.py:1015-1022`); prefill line: `#new-token, #cached-token, #queue-req, #pending-token,
  #bootstrap-req, #inflight-req, #optimistic-req, input throughput` (S3A10/p0).
- Mapping for a side-by-side split: vLLM P `request_queue_time` <-> SGLang `prefill_waiting`+`prefill_bootstrap`;
  vLLM P `request_prefill_time` <-> `prefill_forward`/`chunked_prefill`; vLLM D `request_prefill_time` (KV arrival) <->
  `decode_bootstrap`+`decode_waiting`+`decode_transferred`; vLLM D `request_decode_time` <-> `decode_forward` [2H mapping;
  stage boundaries not compared line by line].

---

## 5. Other first-hand numbers

- llying runs (LY/summary.txt, repo copy): c640 base 463,531; c640 R4 a4w4p 486,737; c768 R4 477,212; c704 R4 256,786 (TTFT p90
  262.67 s); **c704 r4-hipvmm 494,398** (2026-11-24T23:51Z, 56,420 ok, TTFT p50 9.13 s) = llying's current best per
  `LY/HANDOFF.zh-CN.md:55-58`: R4 + `VLLM_ROCM_ENGRAM_HIP_VMM=1` on both legs (Engram tables in driver-allocated HIP VMM host
  memory, 2 MiB pages, not migratable, instead of a /dev/shm userptr; `LY/arms/r4-hipvmm.sh:1-10`) + a router backlog fix
  (`pipeline9.sh`). His notes state (his claim, not re-measured by us): HIP VMM lowered D ITL 9-12%; P is still bound by
  per-token compute with MoE AllGather+ReduceScatter at 32-38% of P GPU time (`HANDOFF.zh-CN.md:57`). Same arm at c640: 465,373.
  c704 r12-p32k 367,981.
- SGLang analogue of the Engram host-table placement: `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, `..._LAYOUT=shared`; how
  SGLang allocates/pins that host table (userptr vs VMM) was not read (open, G12 may be only nominally "=").
- R5 prefill router picks: 63,070 picks, hits/blocks 0.822, mean 1,029.4 blocks/request (from `R5/router_picks.csv.gz`).
- SGLang PD-A S3A10 prefill: log-line mean `input throughput` 17,117 tok/s per rank over 10,841 "Prefill batch" lines (not
  time-weighted; warmup included); late lines show `#new-seq: 1, #new-token: 16384` at 31-33k tok/s with `#pending-token` 640-675k.

## 6. Open questions (with the measurement that answers each)

1. G1 size: prefill seconds per 16k-token chunk with vs without decoder bounded replay on the SGLang PD prefill (FAST screen,
   `#new-token`/time per rank), plus correctness smoke.
2. Is SGLang D under-filled because requests wait in the P bootstrap/prealloc handshake or in the P waiting queue? Scrape
   `num_prefill_bootstrap_queue_reqs`, `num_queue_reqs` (P) and `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`
   (D) every 5 s over a scored window.
3. Which activation dtype aiter `fused_moe` uses for SGLang's PER_1X32 path when `quant_dtype_a` is unset (read aiter
   `fused_moe` in the sglang image, or log it).
4. Does `--prefill-decode-interval` gate admission of transferred requests on a PD decode server (read `SG` decode scheduling loop)?
5. (closed, see §5) `r4-hipvmm` = Engram tables in HIP VMM host memory. Open instead: how SGLang's Engram host table is
   allocated (read `SG/layers/engram*.py`), and whether KFD userptr migration stalls appear on SGLang nodes.
6. Why vLLM P `mooncake_xfer_time_seconds` count (24,696) is below the request count (55,981).
7. SGLang `max_total_num_tokens` 27.7M: per DP rank or per engine; and whether `swa_prefix_tails 12288` limits P prefix reuse
   (compare `swa_token_usage` and `cache_hit_rate` in a scored window).
