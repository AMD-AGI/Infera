# Lens b — vLLM PD code path as llying runs it, and the SGLang 6be0d75 gap list

Revision 2 (2026-11-27 ~05:30 UTC, subagent, read-only; no GPU, no containers). Revision 1 (04:14) is kept as
`vllm_pd_code.v1_0414.md`. Changes vs r1: decode DP-rank choice in our PD-A corrected (it is the router's round-robin, not
`follow_bootstrap_room`, G6); SGLang router dispatch + `--decode-dispatch-limit` added (G3); open question "does SGLang gate decode
admission" answered (G8); max-running semantics per rank vs global (G7); prefill_complete vs HiCache storage constraint (G10);
vLLM saturation override of the admission interval; source-version check of `source/vllm`.

Evidence tags: **[FH]** = read in code / data file / log at the pointer given; **[2H]** = second-hand, arithmetic, or inferred.

Pointer prefixes:
- `V/` = vLLM **0.34.0rc1.dev897+g9c1d45c21** as installed in llying's base image, streamed to
  `yihou/dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/vllm/` (image vLLM minus Infera build-time
  patches PATCHES #6/#7/#9; e.g. `V/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1358` still shows the
  unpatched `FINISHED_LENGTH_CAPPED` test). `yihou/dsv41_vllm_pd_20261119/source/vllm` is main `7a62ca0`, **15 commits ahead** of
  9c1d45c21 [FH `gh api repos/vllm-project/vllm/compare/9c1d45c2...7a62ca0666`: status ahead, ahead_by 15]; the 15 commits touch
  `config/scheduler.py`, `config/speculative.py`, `engine/arg_utils.py` but not the Mooncake/UMBP connectors. Line numbers below are
  from `V/` unless stated.
- `IR/` = Infera Rust router `rust/router/src/` (repo HEAD; `git diff --stat 240c72a4f HEAD -- infera rust` touches only
  `examples/.../hang_watch.sh` [FH]). `IE/` = `infera/engine/vllm/`.
- `KIT/` = `examples/vllm_1p1d_dsv41_flash/`; `PATCHES` = `KIT/PATCHES.md`.
- `LY/` = `llying/vllm-1p1d-dsv41-crusoe-20261123/`; `R5/` = `LY/raw/pd1p1d-c640-r4-a4w4p-1124T0023/` (486,737 tok/s/GPU).
- `SG/` = SGLang **6be0d75ae** (2026-11-11), read with `git -C /home/yihou/dev/git.16-19/sglang show "6be0d75ae:<path>"` (that local
  clone contains the commit; no checkout). `SG/` paths are relative to `python/sglang/srt/` unless they start with `sgl-model-gateway/`.
- `S3A10/` = our SGLang PD-A raw logs `yihou/dsv41_sglang_pd_20261127/debug/raw/openai/s3a10-p4d4-c256/` (P TP4 DPA4 EP4 GPUs 0-3,
  D TP4 DPA4 EP4 GPUs 4-7, MoRI, c256; openai cluster MI355X).

---

## 0. Headline (read first)

1. **Prefill decoder SWA bounded replay: ON in llying's vLLM P, OFF in our SGLang PD P.** [FH] R5 `prefill.log.gz` line 101:
   "Decoder SWA bounded replay: in eager prefill steps, layer 20 writes its KV for every token, and the rest of it and layers 21-39
   run on each request's last 128 tokens only" (default `swa_bounded_replay: bool = True`, `V/config/cache.py:381-386`). SGLang has
   the same feature (`SG/arg_groups/fields/exec_.py:184-192`) but auto-resolves it to False when `disaggregation_mode != "null"` on
   ROCm ("PD on ROCm has not been run with it", `SG/arg_groups/deepseek_v4_hook.py:503-519`); explicit `True` is accepted if no
   incompatible feature is on (`:467-501`; PD-A satisfies attn_dp == tp and `moe_a2a_backend='none'`, S3A10 p0 server_args).
   S3A10 p0 and d0 log `'enable_decoder_swa_bounded_replay': False` [FH]. Its effect on SGLang PD prefill rate is **not measured**.
2. **Per-GPU prefill rate is the largest numeric gap** [2H here; FH in sibling files]: vLLM P computes ~39-43k uncached tok/s per GPU
   (R5 repro / R14 steplog, `research/llying_latest.md` §3); SGLang PD-A P back-to-back ~17.5k tok/s per GPU with D running 15-25 of
   a 64/rank cap (`research/run_data_timesplit.md` lines 86-99). The mechanisms in this lens that act on the prefill rate: G1
   (bounded replay), G2 (A4W4 MoE), G15 (MoE parallel shape), G10 (host prefix tier).
3. **Serial dispatch.** [FH] Infera router posts the decode leg only after the prefill reply when `INFERA_VLLM_MOONCAKE_SERIAL=1`
   (`IR/disagg.rs:419-427,433-503`), so D reserves KV only for finished prefills. SGLang gateway dispatches both legs at once
   (`sgl-model-gateway/src/routers/http/pd_router.rs:780-800`); SGLang decode pre-allocates on arrival by default
   (`disaggregation_decode_allocation_policy='early'`, `SG/arg_groups/fields/disagg.py:59-64`). The engine-side equivalent
   `prefill_complete` exists but is Mooncake-only and excludes prefill HiCache with a storage backend (`SG/arg_groups/
   pd_disaggregation_hook.py:209-247`); the router-side partial equivalent is `--decode-dispatch-limit N` (per prefill worker,
   `sgl-model-gateway/bindings/python/src/sglang_router/router_args.py:402-407`, `.../routers/http/decode_gate.rs`). PD-A used neither.
4. **Decode rank choice.** [FH] vLLM D registers as one worker (`INFERA_VLLM_DP_ENGINE_LB=1`, `IE/args.py:226-240`) and vLLM's DP
   client picks the rank by live `max(client_count*inflight, waiting+running) + waiting*6*max(0, kv_usage-0.5)`
   (`V/v1/engine/core_client.py:1838-1870`). Our PD-A router ran `--dp-aware --decode-policy round_robin`
   (S3A10 `router_cmd.txt`); a dp-aware decode worker gets `data_parallel_rank` in the body (`pd_router.rs:339-363`, unit test
   `:2034-2042`), and the engine's DP controller honours an explicit rank before any load method (`SG/managers/
   data_parallel_controller.py:850-866,881-890`). So D rank = router round-robin, load- and KV-blind.
5. **Router prefix locality.** [FH] Infera kv-aware: engine KV events per DP rank, cost `-w*hits + active_blocks + recent_missed`
   (`IR/policy.rs:330-336`), `w_p=20`, `w_d=2`, plus `--session-affinity prefill` keyed by `X-Session-ID` (`IR/session_affinity.rs:
   125-185`). R5 router log: 63,070 prefill picks, hit ratio 0.8227 by blocks, mean 1,029.4 blocks (128 tok) per request, picks
   split 32,031 / 31,039 over dp0/dp1 [FH, recomputed from `R5/router_picks.csv.gz`, whole log incl. warm-up]. SGLang gateway
   `cache_aware`: approximate char-level radix tree of past requests, switches to min-load when `max-min > 64 && max > 1.5*min`
   (defaults `router_args.py:59-61`; logic `sgl-model-gateway/src/policies/cache_aware.rs:384-470`); no session key in
   `cache_aware` (the `X-SMG-Routing-Key` header is used only by `manual` / `consistent_hashing`, `config/types.rs:283-306`).

---

## 1. The request path in llying's R5 (what runs, where it is in code)

Topology [FH runbook §1.1, R5/*.cmd]: one node, P = DP2 x TP1 (GPUs 0,1), D = DP2 x TP1 (GPUs 2,3); MoE TP across the 2 DP ranks
(AllGather+ReduceScatter, no EP, `KIT/engine/leg.sh:50-51`); score denominator 4 GPUs. R14 (503,150, c704) keeps this path and adds
host-memory placement fixes (`research/llying_latest.md` §2) — not repeated here.

### 1.1 Router (Infera Rust `infera-router`, started as `python3 -m infera.server --router-backend rust`)
| step | mechanism | pointer |
|---|---|---|
| render | DSv4.1 chat rendered byte-exact to vLLM's `deepseek_v41` tokenizer mode, tokenized, hashed into 128-token blocks | `IR/encoding_dsv41.rs`, PATCHES #12 (before the fix: 19,526 picks all `cache_hits=0`) |
| prefix index | per worker, per DP rank, fed by engine KV events over ZMQ (`--kv-event-transport zmq`) | `IR/kv_event.rs`, `IR/policy.rs` |
| P pick | `cost = -w_p*hits + active_blocks + recent` (recent = decayed sum of dispatched MISSED blocks; fully cached pick charges 0) | `IR/policy.rs:330-336,551-597` |
| session affinity | `--session-affinity prefill`: per (model, session, role) binding, TTL 3600 s, cap 65,536; pins constrain selection, accounting still applied | `IR/session_affinity.rs:1-60,125-185`, `IR/config.rs:64-71`; AgentX sets `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` (R5 runtime.env) |
| D pick | D registers as ONE worker; vLLM's DP client picks the rank | `IE/args.py:226-240`, PATCHES #4 |
| room | `room` aligned to the picked P rank (`room - room%dp + rank`); D addresses `engine_id_dp{room%dp}` | `IR/dp.rs:57-65`, `IR/protocol.rs:176-205` |
| guard | P load released at prefill completion (`--pd-prefill-guard-release completion`; default `decode`) | `IR/disagg.rs:730-733`, `IR/config.rs:55-62` |
| dispatch | serial: POST P with `max_tokens=1` + `kv_transfer_params{do_remote_decode, transfer_id}`, read reply, then POST D with `max_tokens-1`, `remote_bootstrap_addr`, `remote_engine_id`, `transfer_id` | `IR/disagg.rs:433-503`, `IR/protocol.rs:161-205` |

### 1.2 Prefill (vLLM DP2 TP1, GPUs 0,1)
| knob / mechanism | value | pointer |
|---|---|---|
| step budget | `--max-num-batched-tokens 16384`; `max_num_seqs` unset -> 1024 per rank on >=160 GiB devices | R5/prefill.cmd; `V/engine/arg_utils.py:3016-3024` |
| graphs | eager prefill steps (`decode_cudagraph_capture_request_sizes: []`), `VLLM_USE_BREAKABLE_CUDAGRAPH=1` | R5/prefill.cmd |
| decoder SWA bounded replay | ON (default) | R5 prefill.log:101, `V/config/cache.py:381-386` |
| MoE | aiter fused MoE, MXFP4 weights; **A4W4** activations by `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` (default is A8W4) | `V/model_executor/layers/fused_moe/config.py:1331-1334,1449-1469`; env comment `V/envs.py` ("Default is a8w4 (FP8)") |
| attention / KV | AITER Triton sparse MLA, `fp8_e4m3` KV, block 128, indexer `mxfp4` + sparse logits; canonical-KV claim keeps the AITER kernel under a connector | R5/prefill.cmd; `IE/gem_mooncake.py:53-56`, PATCHES #8 |
| KV memory | GMU 0.95 with GEM-BO KV allocator (`INFERA_AMD_GEM_ALLOCATOR` + LD_PRELOAD) | `IE/gem_mooncake.py:58-68`, PATCHES #5; R5 bring-up: P 38,199,294 KV tokens/rank |
| host prefix tier | `MultiConnector[Mooncake(producer), UMBPStore(kv_both)]`, one standalone UMBP server, 449 GB DRAM, shared by both P ranks; UMBP loads async by default | R5/prefill.cmd; `V/.../umbp/scheduler.py:259,476-623` |
| Engram | `--engram-config '{"cpu_offload":true}'` | R5/prefill.cmd |
| spec | DSpark K=5, `rejection_sample_method: block` (P runs the drafter on the prompt) | R5/prefill.cmd |
| frontend | `VLLM_USE_RUST_FRONTEND=1` | R5/prefill.cmd |

### 1.3 KV transfer (Mooncake; `IE/gem_mooncake.MooncakeConnector` = upstream + GEM mem pool + canonical KV)
- What [FH]: on `request_finished` of a P leg the scheduler holds the blocks and queues a send, **clipped to the sliding window per
  KV group** (`mooncake_connector.py:1089-1105,1321-1377`). The image patch (#6) also sends for `FINISHED_STOPPED`.
- When [FH]: D admits the request, `get_num_new_matched_tokens` returns `N-1` prompt tokens as an async external load (N-1 because of
  bounded replay: D recomputes the last prompt token, `:1107-1114,1178-1217`); D's worker sends pull metadata over ZMQ to the P
  side-channel; a P sender thread does `TransferOp.WRITE` into D's blocks (`:2302-2340`). Whole request after prefill finished,
  not per chunk, not per layer.
- How [FH]: RDMA loopback on one NIC (`ionic_2`) for all 4 GPUs, `MC_DISABLE_HIP=1`; `num_workers` 10 sender threads, 2x tasks
  (`:1415-1421`); KV leases optional (`:728-735`, not set in R5).
- Cost [FH R5/analysis/compare.txt, quoted from r1]: P `vllm:mooncake_xfer_time_seconds` n=24,696, mean 28 ms, p90 63 ms; D
  `request_prefill_time` (= KV arrival + 1-token step) mean 0.196 s.

### 1.4 Decode (vLLM DP2 TP1, GPUs 2,3)
| knob / mechanism | value | pointer |
|---|---|---|
| KV capacity | 40,722,895 tokens/rank (GMU 0.95, GEM BOs); KV use avg 0.60 p90 0.72 | R5 decode.log; compare.txt |
| max running | `max_num_seqs` unset -> 1024, **per DP rank** | `V/engine/arg_utils.py:3016-3024`; `V/config/scheduler.py:125-129` |
| graphs | `cudagraph_mode FULL_DECODE_ONLY`, `max_cudagraph_capture_size 1728` (= 288 req x 6 tokens) | R5/decode.cmd |
| admission cadence | `--prefill-schedule-interval 2`: new (KV-arrived) requests scheduled only on every 2nd step, aligned across DP ranks by `step_counter`; overridden when the last admitting step was capacity-bound | `V/v1/engine/core.py:700-704,2748-2755`; `V/v1/core/sched/scheduler.py:761-763,1670-1674` |
| new-request cost | 1 recomputed prompt token per new request (N-1 pulled) | `mooncake_connector.py:1107-1114` |
| DP balance | live waiting/running/inflight + KV-pressure penalty on waiting | `V/v1/engine/core_client.py:1838-1870` |
| spec | DSpark K=5, `rejection_sample_method: synthetic`, `synthetic_acceptance_length 3.51` (6 query tokens/req) | R5/decode.cmd; `V/config/speculative.py:121,673,703` |
| prefix cache | off (`--no-enable-prefix-caching`) | R5/decode.cmd |

Measured decode shape of our R5-config repro (crusoe v3-033, 489,954) [FH `yihou/dsv41_vllm_pd_20261119/results/
llying_repro_steplog_20261124/decode_shape_summary.json`, 82,301 real steps over the 3600 s window]: running reqs per rank
time-weighted mean 210, p50 219, p90 252, max 282; tokens/req 6.0 (all steps); query tokens/step p50 1,314; context/req p50 167k;
step p50 99 ms; 100% steps in FULL mode.

### 1.5 Where the 640 lanes are (R5 scored window) [FH compare.txt, quoted from r1]
D running 209.7 + 209.1 = 419 (65% of 640); D waiting 7.6; P running 6.8; P waiting 59; the rest in client idle gaps, router and
transfer [2H: remainder by subtraction].

---

## 2. Gap list: mechanism -> SGLang 6be0d75 equivalent

Status: **=** equivalent exists and PD-A used it; **~** exists but off / different in PD-A; **x** not found.

| # | vLLM / Infera mechanism | SGLang 6be0d75 | status / note |
|---|---|---|---|
| G1 | P decoder SWA bounded replay ON (`V/config/cache.py:381-386`) | `--enable-decoder-swa-bounded-replay` (`SG/arg_groups/fields/exec_.py:184-192`); auto False for PD on ROCm (`SG/arg_groups/deepseek_v4_hook.py:503-519`) | **~** PD-A False [FH S3A10]. Upstream says untested on ROCm PD; correctness must be checked. |
| G2 | P MoE A4W4 (`V/.../fused_moe/config.py:1449-1469`) | aiter runner sets `quant_dtype_a=fp8` only for interleaved gate/up on gfx95 bf16 input (`SG/layers/moe/moe_runner/aiter.py:317-327`); DSv4 MXFP4 path uses `AiterQuantType.PER_1X32` (`SG/layers/quantization/mxfp4.py:1694-1735`) | **x** no DSv4.1 A4W4 switch found. Activation dtype actually used by SGLang's path not established (open Q3). |
| G3 | Serial legs; D reserves KV after P reply (`IR/disagg.rs:419-503`) | engine: `--disaggregation-decode-allocation-policy prefill_complete` (`SG/arg_groups/fields/disagg.py:59-64`), Mooncake only, TP==attn-DP, no prefill HiCache other than L2 write_back, no staging buffers, no Rust bootstrap (`SG/arg_groups/pd_disaggregation_hook.py:209-247`); router: concurrent legs (`pd_router.rs:780-800`) with optional `--decode-dispatch-limit` per prefill worker (`router_args.py:402-407`, `decode_gate.rs`) | **~** PD-A: MoRI, `early`, no dispatch limit [FH S3A10 server_args, router_cmd.txt]. |
| G4 | Whole-request KV WRITE after P finishes, SW-clipped (`mooncake_connector.py:1089-1105,1321-1377,2302-2340`) | per-chunk `send_kv_chunk` during prefill, last chunk at end (`SG/disaggregation/prefill.py:1659-1700`); window tails aligned (`SG/disaggregation/mooncake/conn.py:2213`) | **~** different design; SGLang-side transfer cost not measured here. |
| G5 | KV-event exact-prefix per-DP-rank routing, `w_p=20`, `w_d=2`, session affinity on P | gateway `cache_aware` (approx text tree, min-load fallback at abs 64 / rel 1.5) + `--dp-aware`; `consistent_hashing`/`manual` take `X-SMG-Routing-Key` | **~** PD-A `--prefill-policy cache_aware`, no session key. Infera router already speaks the SGLang bootstrap protocol (`IR/disagg.rs:153-160`) — r1 also found `infera/engine/sglang/worker.py` wiring SGLang KV events (not re-read in r2). DSv4.1 render parity for SGLang's chat template (thinking on, effort high) unverified. |
| G6 | D rank by live load + KV pressure inside vLLM (`core_client.py:1838-1870`) | DP controller methods `round_robin / follow_bootstrap_room / total_requests / total_tokens` (`SG/arg_groups/fields/parallel.py:95-106`; `SG/managers/data_parallel_controller.py:121-152`), but an explicit `data_parallel_rank` from a `--dp-aware` router wins (`:850-866`) | **~** PD-A: router round-robin over 4 decode ranks (correction to r1, which named `follow_bootstrap_room`). `total_requests`/`total_tokens` need the router NOT to pin the decode rank; no KV-pressure term in SGLang. |
| G7 | D max running 1024 per rank (unset); observed p50 219/rank; graphs to 288 req | `--max-running-requests` is engine-global, per rank = `//attn_dp_size` (`SG/mem_cache/kv_cache_configurator.py:188-191`); `--cuda-graph-max-bs-decode` | **~** PD-A: 256 -> 64/rank, graph bs 64 [FH S3A10 d0 server.log:717 and server_args]; D ran 15-25/rank (`run_data_timesplit.md`), so the cap did not bind in PD-A. |
| G8 | D admits new requests every 2nd step, each new request costs a 1-token recompute | D merges transferred requests every scheduler iteration as a "prebuilt" batch ("fake completed prefill", no forward), limited by free running slots (`SG/disaggregation/decode.py:4168-4198,4341-4400`) | **n/a** (different design; r1 open question 4 closed: no `prefill-decode-interval` gate in this path). |
| G9 | GMU 0.95 + GEM-BO KV: D 40.7M, P 38.2M tokens/rank | `--mem-fraction-static 0.85`: D 27,682,816, P 27,209,472 `max_total_num_tokens` (logged per DP rank "DP0 TP0") | **~** token counts are not directly comparable (SWA/compressed pools counted differently; not established). |
| G10 | P host tier UMBP 449 GB, both P ranks share it; bench prefix hit ~0.98 | HiCache (`--enable-hierarchical-cache`) with UMBP storage backend present (`SG/mem_cache/storage/backend_factory.py:284-285`, `SG/mem_cache/storage/umbp/`) | **~** off in PD-A (`'enable_hierarchical_cache': False`). With `prefill_complete` only L2 write_back is allowed (G3). |
| G11 | DSpark K=5, synthetic AL 3.51 on D, block on P | `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`, `SGLANG_SIMULATE_ACC_LEN=3.51` (`scripts/sgl/s3_pd_lib.sh`); PD support `SG/speculative/dspark_disaggregation.py` | **=** |
| G12 | Engram tables in host memory (R14: HIP VMM) | `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, layout shared | **= nominal**; SGLang host-table allocation (userptr vs VMM) not read. |
| G13 | fp8_e4m3 KV + AITER sparse MLA + mxfp4 indexer | SGLang DSv4 forces fp8_e4m3 on this path (r1: S3A10 log); `SGLANG_HIP_FP4_INDEXER_ROWGROUP=1`, `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL` | **= [2H]** kernel parity not compared. |
| G14 | Rust HTTP frontend | `SGLANG_RUST_SERVER` exists (named in `pd_disaggregation_hook.py:244-245`) | **~** PD-A Python server + `--tokenizer-worker-num 2`; effect unknown. |
| G15 | P and D each DP2 x TP1 with MoE TP2 (AG+RS) on 2 GPUs; P:D GPUs 1:1 | PD-A: TP4 DPA4 EP4 per role, 4+4 GPUs | **~** a 2-GPU-per-role SGLang shape not tried. |
| G16 | 16k-token eager P steps, FCFS + router affinity | PD-A P: `chunked_prefill_size 16384` (logged), `shortest-prefill-first`, `swa_prefix_tails 12288` | **=** chunk; policy differs. |
| G17 | Mooncake 10 sender threads (x2 tasks) | Mooncake: `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE` default `min(max(4, cpu/2//8), 12)`, `QUEUE_SIZE` 4 (`SG/disaggregation/mooncake/conn.py:334-350`); MoRI: `SGLANG_MORI_NUM_WORKERS=4` set in PD-A | **~** |

---

## 3. Candidate levers for SGLang PD (from this lens; none measured on SGLang yet)

1. **G1** bounded replay on the PD prefill (both roles must agree on what D recomputes — check that SGLang's D side handles the
   last-window rebuild under PD before trusting outputs). A/B on a FAST-1200 screen; metric: P computed tok/s per GPU and P queue.
2. **G6** decode load balance: drop `--dp-aware` for the decode pool (or use a load-aware decode policy) and set
   `--load-balance-method total_requests` (or `total_tokens`) on D; metric: per-rank `#running-req` spread and
   `dp_attention_token_imbalance_ratio`.
3. **G3** serial-like admission: Mooncake + `prefill_complete` on both roles, or keep MoRI and try `--decode-dispatch-limit`;
   metric: P bootstrap queue, D prealloc/transfer queues, D running.
4. **G5** Infera Rust router in front of SGLang engines (kv-aware + session affinity), after a two-turn render-parity probe.
5. **G2** port DSv4.1 A4W4 prefill MoE into SGLang's aiter runner (op-level A/B first).
6. **G15/G7/G9** decode density and 2-GPU roles, only once P is no longer the queue.
7. **G10** prefill HiCache (UMBP/L2) if the P cache-hit split shows misses a host tier would serve.

---

## 4. Queue / time-split statistics on each side

vLLM (R5 capture):
- Prometheus per engine / DP rank: gauges `vllm:num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc`; histograms
  `request_queue_time_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`, `time_to_first_token_seconds`,
  `inter_token_latency_seconds`, `e2e_request_latency_seconds`, `mooncake_xfer_time_seconds` (P) [FH R5/analysis/compare.txt].
  Router: `infera_request_duration_seconds`, `infera_time_to_first_token_seconds`, `infera_request_inflight`, session-affinity
  counters (`IR/session_affinity.rs` `metrics()`), render parity gauge; pick log `router_picks.csv`
  (`time,role,picked,cache_hits,request_blocks,active_blocks`) [FH header of `R5/router_picks.csv.gz`].
- Per-step recorder `LY/instr/vpd_steplog.py` (wraps `GPUModelRunner.execute_model`, model runner V2), one CSV row per step:
  `wall, dt_ms, cpu_ms, rank, dummy, reqs, toks, maxq, n_dec, n_small, n_big, big_toks, n_new, n_new_small, new_big_toks,
  n_preempted, mode, desc_toks, desc_reqs, uniform, ctx_sum, ctx_max`; memory rows every 500 steps; optional begin rows
  (`LY/instr/vpd_steplog.py:1-20,63-70`) [FH].
- Rust frontend 10 s log line: prompt/generation throughput, Reqs Running/Waiting, KV used, prefix and external prefix hit [FH r1].

SGLang 6be0d75 (names from r1, read in S2 `metrics_after_0.txt` and `SG/observability/req_time_stats.py:155-280`; not re-read in r2):
- Queues: `sglang:num_running_reqs`, `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_prefill_inflight_queue_reqs`,
  `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`, `num_retracted_reqs`, `pending_prealloc_token_usage`.
- Capacity: `token_usage`, `full_token_usage`, `swa_token_usage`, `cache_hit_rate`, `cached_tokens_total`.
- Time: `per_stage_req_latency_seconds{stage}` (`prefill_waiting, prefill_bootstrap, prefill_forward, chunked_prefill,
  prefill_transfer_kv_cache, decode_prepare, decode_bootstrap, decode_waiting, decode_transferred, decode_forward, ...`),
  `scheduler_stage_seconds_total`, `scheduler_idle_seconds_total`, `dp_attention_sync_wait_seconds`,
  `dp_attention_token_imbalance_ratio`. Gateway: `RequestPDSentEvent` per pair (`pd_router.rs:768-772`).
- Mapping [2H, stage boundaries not compared line by line]: vLLM P `request_queue_time` <-> `prefill_waiting`+`prefill_bootstrap`;
  P `request_prefill_time` <-> `prefill_forward`/`chunked_prefill`; D `request_prefill_time` <-> `decode_bootstrap`+`decode_waiting`+
  `decode_transferred`; D `request_decode_time` <-> `decode_forward`. vLLM's per-step `reqs` per rank <-> SGLang decode log
  `#running-req`.

---

## 5. Open questions (with the measurement that answers each)

1. G1 size and correctness on SGLang PD: P computed tok/s per GPU with vs without bounded replay at fixed config, plus a smoke + needle.
2. Q3: activation dtype of SGLang's DSv4 aiter `PER_1X32` MoE when `quant_dtype_a` is unset — read aiter `fused_moe` in the SGLang
   image, or kernel names in a P rocprof trace (a4w4 vs a8w4 FlyDSL kernels).
3. Does D under-fill in PD-A come from P rate, from the early-prealloc handshake, or from round-robin rank imbalance? Scrape P
   `num_queue_reqs`/`num_prefill_bootstrap_queue_reqs` and D `num_decode_prealloc_queue_reqs`/`num_decode_transfer_queue_reqs` and
   per-rank `num_running_reqs` every 5 s over a scored window.
4. Why vLLM P `mooncake_xfer_time_seconds` count (24,696) is below the request count (55,981 ok) — read connector stats code path.
5. Whether SGLang `max_total_num_tokens` and vLLM "KV tokens/rank" count the same thing for DSv4.1 (SWA + compressed groups).
6. How SGLang allocates the Engram host table (userptr vs HIP VMM), given llying's R10b/R14 HIP-VMM move.
