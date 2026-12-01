# q15: D dp-rank imbalance under router power_of_two (r47), 2026-12-01 00:20Z

## Observation [FH]
- r47 (r46b + `--decode-policy power_of_two`), measurement, d0 log 00:07:44: DP0 running 113, KV 0.73, prealloc 44, transfer 127;
  DP1 running 16, KV 1.00, prealloc 209, transfer 183. Earlier (00:0x) DP1 23/0.99/237/203 vs DP0 115/0.60/0/100.
- r46b (round_robin) at 23:10: DP0 prealloc 235, DP1 0. So the skew exists under both policies, on different ranks.
- Router polls D `/v1/loads` every 30 s (d0 server.log: 00:07:46, 00:08:16, 00:08:46, ...).

## Code read [FH, sglang 6be0d75ae]
- `--dp-aware`: decode worker = url@dp_rank; pd_router.rs prepare_worker_request -> worker.prepare_request sets data_parallel_rank;
  data_parallel_controller.maybe_external_dp_rank_routing honours it. So the router's decode policy picks the D dp rank.
- policies/power_of_two.rs: picks two distinct healthy workers at random. With 2 D dp ranks both are always candidates, so the
  choice is deterministic: lower cached `num_total_tokens` wins (metric Tokens, default). The cache is replaced only by
  worker_manager.rs monitor_loop -> update_loads, once per poll interval.
- D load (load_inquirer.py get_loads) = KV used tokens + seqlen of prealloc + retracted queues.
- Consequence (code-level, not measured per request): between two polls every decode choice goes to the same rank (the one that
  was lighter at the last poll). At ~6-7 req/s and 30 s that is ~200 requests per window, the same order as the prealloc pile seen.
  Router per-request selection logging (debug level) would confirm it; not captured.

## Lever (staged, not run)
- `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests` (power_of_two.rs:36-44): selects min by workers[idx].load() (router-side live
  in-flight count; pd_router.rs WorkerLoadGuard on decode spans the request) then cached tokens. Live, no poll staleness.
- Kit: s3_pd_lib6.sh (PD_RT_ENV), s3_pd_np1d6.sh, chain go_np1d14.sh (RTENV, tag "lr"), launch_r48lr_yihou.sh (2P1D, c960).
