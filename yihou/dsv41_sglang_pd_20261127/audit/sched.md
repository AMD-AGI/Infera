# Audit: scheduler / router / client decisions in the current SGLang PD launch (2026-11-27)

Scope: read-only audit of the launch `scripts/sgl/s3_pd_lib.sh` + `s3_pd_a_p4d4.sh` (two containers, PD_PIDHOST=0,
PD_PID_OFFSET_d0=30000, PD_STAGGER=0, PD_MODE=fast, PD_XFER=mooncake, PD_IB=ionic_2, c768). No GPU job was run.
Paths: `L` = `yihou/dsv41_vllm_pd_20261119/scripts/sgl/`, `R` = `yihou/dsv41_sglang_pd_20261127/research/`,
`GW` = `yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/sgl-model-gateway/src/`,
`SRT` = `yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/srt/`, `SK` = `~/.claude/skills/pd-agentx-tuning/handoffs/`.
Labels: [FH] read today at the pointer; [2H] someone else's claim or my arithmetic/inference.

## Summary
- fix_now: none. Nothing in this group is clearly wrong AND has strong cheap evidence.
- test (ranked): (1) prefill session affinity via sglang-router `manual` policy on the X-SMG-Routing-Key the client
  already sends; (2) decode `--stream-interval 32`; (3) prefill delayer on P (wrongly dropped as "colocated-only");
  (4) load-aware decode pick (power_of_two least_requests) instead of round_robin; (5) router connection pool / listen
  backlog / cache_aware tree size at c768 (measure first); (6) c1024 point after c768 is clean.
- discuss: Infera Rust router (llying) in front of SGLang engines; decode-dispatch-limit.
- keep: dp-aware, cache_aware as the baseline P policy, follow_bootstrap_room + FORCE_QUERY=1, SPF, no
  prefill-decode-interval, decode polling interval 1, router timeouts / retries / breaker off, router nofile, FAST for
  screening only, c768 as the tuning point.

## Items

### 1. Router prefill policy `cache_aware` (with `--dp-aware`)
- Current: `--prefill-policy cache_aware`, defaults cache_threshold 0.3, balance abs 64 / rel 1.5, max_tree_size 2^26,
  eviction every 60 s [FH L/s3_pd_lib.sh:158; GW/../bindings/python/src/sglang_router/router_args.py:59-63].
- Origin: copied from #5034 colocated (router cache_aware, dp-aware) [FH R/sglang_pd_code.md:214].
- Evidence for change:
  - cache_aware has no session key; X-SMG-Routing-Key is used only by `manual` / `consistent_hashing` [FH GW/config/types.rs:283-306].
  - It falls back to min-load when max-min > 64 and max > 1.5*min, i.e. affinity can break under bursts [FH R/vllm_pd_code.md:60, GW/policies/cache_aware.rs:~405-420].
  - Tree cap is per worker in characters (`tenant_char_count`, LRU leaf eviction) [FH GW/policies/tree.rs:718-790]. At c768
    over 4 P ranks = 192 sessions/rank x ISL mean 126.8k tokens [FH s3g README] the live text per rank may exceed 67M chars
    [2H arithmetic; chars/token not measured]. measure: router debug log "Used size per tenant" or count of evictions at c768.
  - KB: prefill session affinity was the largest router lever (+12.1 % 3P1D C144, +2.15 % P8D8) [2H SK/router/README.md takeaway 3].
  - llying (session affinity prefill, TTL 3600) and GB300 (Dynamo KV router + session affinity TTL 14400) both pin sessions [FH R/vllm_pd_code.md:78; R/ix_sglang_dsv41.md:177].
- Alternative: see item 2 (manual policy). Keep cache_aware as the A arm.
- Verdict: keep (baseline arm of item 2).

### 2. KV-aware / session-affinity prefill routing (missing; GB300, llying, KB all have it)
- Current: none. But the client already sends a session key: `AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true`
  [FH L/s3_pd_lib.sh:188]; IX changelog says routing on the correlation id keeps "multi-turn sessions ... on the DP rank
  holding their prefix" [2H IX perf-changelog.yaml:6897], i.e. the correlation id is per session [2H].
- Evidence: sglang-router `manual` policy = sticky routing by X-SMG-Routing-Key, idle TTL default 14400 s (same as GB300),
  `--assignment-mode min_load` for new keys [FH GW/config/types.rs:285-301; router_args.py:62-65,340-353]. PD router passes the
  request headers into select_worker for both legs [FH GW/routers/http/pd_router.rs:1078-1084,1190].
  Prefill-only pinning: decode session pinning was -4.0 % in KB (hot ranks) [2H SK/router/README.md takeaway 3].
- Alternative: `--prefill-policy manual --assignment-mode min_load` (or `consistent_hashing`), decode unchanged.
  Caveats: pure stickiness ignores load (imbalance risk); `--assignment-mode` is a global router arg, check that it does not
  change the decode policy. measure: per-P-rank `sglang:num_requests_total{dp_rank}` spread and P `cached_tokens_total` /
  prompt tokens (hit rate), A vs B at c768.
- Verdict: test (rank 1 in this group; zero code, one router flag).

### 3. Router decode policy `round_robin` (dp-aware pins the D rank)
- Current: `--decode-policy round_robin` [FH L/s3_pd_lib.sh:158]. With `--dp-aware` the router writes
  `data_parallel_rank`, which wins over the engine LB method, so D rank = router round robin, load- and KV-blind
  [FH R/vllm_pd_code.md:52-55,144; SRT/managers/data_parallel_controller.py:853-866 per R/sglang_pd_code.md:34-36].
- Origin: 11-24 PD-A bring-up (copied with the P policy).
- Evidence: IX V4-Pro MI355X disagg at c192+ uses decode `power_of_two` + `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests`
  [FH R/sglang_pd_code.md:37-38; GW/policies/power_of_two.rs:15-45]. KB R2 (decode pick by token demand) +6.6 %, pays only when a
  D rank is KV-full while others have room [2H SK/router/README.md takeaway 5]. vLLM (llying) picks D rank by live load + KV
  pressure [FH R/vllm_pd_code.md:144]. GB300 uses round robin + engine `total_requests` [FH R/ix_sglang_dsv41.md:201].
  At c256 D ran 74.7 running summed over 4 ranks [FH s3g README]; per-rank spread was not extracted. At c768 with
  MR_D=768 (192/rank) imbalance can bind.
- Alternative: `--decode-policy power_of_two` + `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests` in the router container.
  measure first: per-D-rank `num_running_reqs` + `token_usage` spread (max/min) in the c768 gauges; if spread small, skip.
- Verdict: test (only if the c768 per-rank spread shows imbalance).

### 4. `--dp-aware`
- Current: on [FH L/s3_pd_lib.sh:158].
- Origin: needed for per-DP-rank P affinity; without it the router sees one P worker [FH debug/dp_rank_nic_pairing.md:25,199-202].
- Evidence for change: dropping it is the only no-patch way to get P_i -> D_i pairing [FH dp_rank_nic_pairing.md:87-88],
  which mattered for per-rank NIC pairing under MoRI. With Mooncake on one NIC (ionic_2) pairing is not required [2H].
- Verdict: keep.

### 5. Engine `--load-balance-method follow_bootstrap_room` + `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1`
- Current: both roles follow_bootstrap_room; FORCE_QUERY=1 [FH L/s3_pd_a_p4d4.sh:13; L/s3_pd_lib.sh:80].
- Origin: s3a7 router warning + 502 warmups; s3a8 smoke "follow_bootstrap_room conflict" [FH comments L/s3_pd_a_p4d4.sh:5-6, L/s3_pd_lib.sh:67-69].
- Evidence: with a dp-aware router the LB method is only a fallback (routed_dp_rank wins); FORCE_QUERY=1 only permits a
  router P rank != room % 4 [FH dp_rank_nic_pairing.md:61-79]. #5034 used total_requests, but there too the router pins.
  Not tied to MoRI (it is a bootstrap-protocol setting, Mooncake reads the same path) [2H].
- Alternative: engine total_requests only matters if the router stops pinning D (item 3 alt does not unpin).
- Verdict: keep.

### 6. Prefill `--schedule-policy shortest-prefill-first`
- Current: P SPF; D default fcfs [FH L/s3_pd_a_p4d4.sh:15].
- Origin: #5034 colocated [FH R/sglang_pd_code.md:207].
- Evidence: KB +15.4 % (2P1D GLM, 2H, one run per arm), no aging -> extreme TTFT tail (max 685-1182 s); hrrn is the aging
  fallback [2H SK/prefill-spf/README.md:9-17]. GB300 PD recipe does not set it [FH R/ix_sglang_dsv41.md:183-187]; B200 IX
  recipes use SPF [FH IX b200 agentic.yaml:88].
- Alternative: hrrn if c768 TTFT max explodes / requests time out.
- Verdict: keep; measure: TTFT max and error count at c768.

### 7. Prefill delayer on P (dropped in PD as "colocated-only")
- Current: not set on either role [FH L/s3_pd_lib.sh:94-95 comment; R/sglang_pd_code.md:72].
- Origin: 11-24, PD_COMMON comment groups `--enable-prefill-delayer / --prefill-delayer-* / --prefill-decode-interval` as
  colocated-only knobs.
- Evidence for change: that grouping is wrong for the delayer. In 6be0d75 the delayer is ignored only on the decode engine;
  on a prefill engine it is constructed [FH SRT/managers/scheduler.py:1536-1552] and used in `get_new_batch_prefill`
  [FH SRT/managers/scheduler.py:4380-4398], which the PD prefill path calls [FH SRT/disaggregation/prefill.py:772]. Its purpose
  is DP-attention idle reduction (all-gather negotiation across DP ranks) [FH SRT/arg_groups/fields/schedule.py:232-234;
  SRT/managers/prefill_delayer.py:144-166,375]. Our P is DPA4 and "all 4 PD-A P ranks share the 0.92 s gap (DP sync)"
  [2H R/BASELINE.md:143]. #5034 used it with low watermark 0.85 [FH R/ix_sglang_dsv41.md:116]. Effect in PD: never measured.
- Alternative: P `--enable-prefill-delayer --prefill-delayer-token-usage-low-watermark 0.85` (as #5034); semantics of the
  watermark vs P token_usage 0.115 mean [FH s3g README] not read. measure: P input tok/s per GPU and
  `prefill_delayer` histograms, A/B at c768.
- Verdict: test.

### 8. `--prefill-decode-interval` (dropped in PD)
- Current: not set; default resolves to 0 [FH SRT/arg_groups/validation_hook.py:790-799].
- Evidence: a P engine runs no decode batches; D merges arrivals as prebuilt batches, no interval gate [FH R/vllm_pd_code.md:146].
- Verdict: keep (n/a in PD).

### 9. Decode `--disaggregation-decode-polling-interval`
- Current: default 1 [FH R/sglang_pd_code.md:123].
- Evidence: GB300 moved 8 -> back to 1 ("each admission batch stalled the decode loop about 2 ms") [2H R/ix_sglang_dsv41.md:216].
- Verdict: keep.

### 10. `--stream-interval` (default 1 on both roles)
- Current: unset = 1 [FH L/s3_pd_lib.sh:96-99 has no flag; R/sglang_pd_code.md:217].
- Origin: never decided; #5034 colocated also 1.
- Evidence: GB300 PD 32 on both roles ("a prefill worker streams only the first token") [2H R/ix_sglang_dsv41.md:187,202,222];
  IX V4-Pro MI355X disagg 20 [FH R/sglang_pd_code.md:217]; D scheduler CPU get_next_batch 34 % + process_batch_result 43 %
  of loop time at c256 [FH R/sglang_pd_code.md:244]; KB GLM decode 30: +0.9 % (noise, kept) [2H SK/decode/README.md:148].
  At c768 D runs up to 192/rank, so per-token output work grows [2H].
- Alternative: D `--stream-interval 32` (P irrelevant). Check that the aiperf ITL/interactivity metadata stays valid with
  32-token chunks (it changes chunk timing, not tokens). measure: D loop CPU split and score.
- Verdict: test (cheap; can ride with another D-side change only if the user accepts a combined arm).

### 11. Frontend `--tokenizer-worker-num 2`
- Current: 2 both roles [FH L/s3_pd_lib.sh:99].
- Origin: #5034 [FH R/sglang_pd_code.md:217].
- Evidence: IX MI355X DPA arm used tokenizer workers = TP [2H IX perf-changelog.yaml:6899]; KB tokenizer 4: +1.7 / -2.3 %
  (noise) [2H SK/decode/README.md:95]; GB300 decode gateway 16 workers "one gateway process saturates a CPU core serving 16
  DP ranks" [2H R/ix_sglang_dsv41.md:213].
- measure: per-process CPU (top/py-spy) of D TokenizerManager/detokenizer at c768; act only if pegged.
- Verdict: test (conditional on the CPU measurement).

### 12. Prefill `--max-running-requests 256` (64/rank)
- Current: PD_MR_P=256 [FH L/s3_pd_a_p4d4.sh:11].
- Evidence: GB300 prefill 64/rank ("absorbs the client's turn burst") [2H R/ix_sglang_dsv41.md:186]. P metadata slots
  = 2 x MR per rank [FH R/sglang_pd_code.md:46]. At c256 P running+inflight+waiting summed ~38 mean, 33 max running [FH s3g README].
- measure: at c768, P bootstrap queue and running vs 64/rank cap.
- Verdict: keep.

### 13. Router timeouts / retries / breaker / health check
- Current: connect 900 s, request 14400 s, `--disable-health-check --disable-retries --disable-circuit-breaker`;
  engines SGLANG_TIMEOUT_KEEP_ALIVE=900, BOOTSTRAP/WAITING timeout 3600; client AIPERF_HTTP_TCP_USER_TIMEOUT=900000,
  AGENTIC_WARMUP_GRACE_PERIOD 3600 [FH L/s3_pd_lib.sh:78-79,157-159,188].
- Evidence: KB left breaker at default with no open events; nothing points at these [2H SK/router/README.md, case-best-stack-llr37:246].
- Verdict: keep.

### 14. Router `--ulimit nofile=1048576` (router container)
- Current: set [FH L/s3_pd_lib.sh:164]; added 11-27 after 502 "error sending request" aborted s3h/s3h2/s3k warmups at
  c512/c768; EMFILE not logged (hypothesis) [FH comment L/s3_pd_lib.sh:160-163].
- Verdict: keep (cheap, correct regardless). measure: `/proc/<router pid>/limits` and whether the 502 recurs.

### 15. Router listen backlog and connection pool at c768 (missing knobs)
- Current: no backlog knob exists in the gateway source (grep "backlog" empty; plain bind) [FH GW/server.rs:1050-1060];
  upstream pool `pool_max_idle_per_host` default 500, idle timeout 50 s [FH router_args.py:174-177].
- Evidence: llying needed listen backlog 4096 (LD_PRELOAD shim) because of "connection resets at the warm-up switch" at c704
  [FH R/llying_latest.md:54,60]. Our c768 > 500 idle per host (all 4 DP workers of one engine share one URL) [2H].
- Alternative: `--pool-max-idle-per-host 2048`; host/container `net.core.somaxconn` + a backlog shim like llying.
- measure first: `nstat -az TcpExtListenOverflows TcpExtListenDrops` before/after the warm-up switch, router log 502 count.
- Verdict: test (measure-gated).

### 16. sglang-router vs Infera Rust router (llying)
- Current: sglang-router 0.3.2 [FH L/s3_pd_lib.sh:186].
- Evidence: llying's router = exact per-DP-rank prefix from engine KV events, session affinity, guard release at
  completion (R1), serial legs [FH R/vllm_pd_code.md:72-80]; it already speaks the SGLang bootstrap protocol [FH R/vllm_pd_code.md:143];
  KB SGLang stack used it (R1 +5.44 %, R2 +6.6 %, affinity) [2H SK/router/README.md]. DSv4.1 render parity for SGLang's
  chat template is unverified [FH R/vllm_pd_code.md:143]. Serial legs interact with SGLang's P-waits-for-D-prealloc
  (optimistic_prefill_attempts=0) [FH R/sglang_pd_code.md:43-47]; effect unknown.
- Verdict: discuss (engineering cost; try item 2 first, which gets session affinity with no new component).

### 17. `--decode-dispatch-limit` (missing)
- Current: not set [FH R/sglang_pd_code.md:32-33].
- Evidence: it delays the decode pick; but P computes only after D prealloc [FH R/sglang_pd_code.md:43-47], so delaying
  the D leg also delays P compute [2H inference]. No KB/IX run uses it [FH R/sglang_pd_code.md:33].
- Verdict: discuss (low priority; only if D prealloc holds KV for queued P work).

### 18. Client mode FAST (1200 s) and concurrency c768
- Current: PD_MODE=fast -> AIPERF_EXPERIMENTAL_FAST=1, 1200 s, 1 warmup req/lane, "screening only, never for comparisons"
  [FH L/../kit/run_point.sh:12,71]; c768 = 96 sessions/GPU on 8 GPUs.
- Evidence: KB 1800 s reads ~6 % below 3600 s on GLM [2H R/BASELINE.md:24]; llying c704 on 4 GPUs = 176/GPU; GB300 185-220/GPU
  [FH R/ix_sglang_dsv41.md:298, R/llying_latest.md:46]. User rule: tune at c768 (c512/c1024 ok).
- Alternative: compare only FAST vs FAST of the same window; 3600 s official for any claim; c1024 (128/GPU) once c768 runs clean.
- Verdict: keep (c768, FAST for screens); c1024 = test later.

## Open measurements (from items above)
1. Per-rank spread (P and D) of running / token_usage at c768 (items 2, 3).
2. cache_aware tree eviction under c768 (item 1).
3. ListenOverflows + router 502 count at the warm-up switch (items 14, 15).
4. D frontend / scheduler CPU at c768 (items 10, 11).
5. TTFT max and errors at c768 with SPF (item 6).
