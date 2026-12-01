# q14 - SGLang PD router: what each prefill policy sees as "load" (2026-11-30 11:45Z)

Source: sglang 6be0d75ae (the serving image's commit), `git -C /home/yihou/dev/git.16-19/sglang show 6be0d75ae:<path>`. First-hand code read.

## cache_aware (r24..r30e default)
- Imbalance fallback (policies/cache_aware.rs:406-413) compares `worker.load()`: max-min > balance_abs_threshold AND max > min*rel.
- `worker.load()` is the in-router atomic counter driven by `WorkerLoadGuard` (core/worker.rs:1140-1178).
- In PD streaming the prefill guard is attached to the response body (routers/http/pd_router.rs:1307-1309), so a P's load counts a
  request until its decode stream ends -> P load ~ in-flight sessions, not P backlog. Observed: r30e v3-121 P1 queue 157/rank, P0 idle.

## round_robin (r31/r32/r33)
- Balanced arrival, no prefix affinity. Observed r31 v3-121 wave 2: cached-token > 0 in 77/7283 (P0) and 55/9944 (P1) prefill batches.

## power_of_two (not tried yet)
- Only policy that consumes polled engine load (core/worker_manager.rs monitor_loop -> policy.update_loads; other policies ignore it).
- Metric default Tokens (env SGLANG_ROUTER_P2C_LOAD_METRIC=requests|least_requests to change; policies/power_of_two.rs:36-44).
- Polled value per dp_rank = /v1/loads num_total_tokens (worker_manager.rs:240-254) = KV used tokens + seqlen of waiting + bootstrap
  queue requests on P (scheduler_components/load_inquirer.py:108-145) -> reflects P backlog, refreshed every load_check_interval_secs
  (config default 60, python binding 5).
- No prefix affinity either (two random candidates, lower load wins).

## Gap
None of the shipped policies combines prefix affinity with a P-backlog signal. Options: (a) router patch - drop the prefill guard when the
prefill leg finishes / feed polled loads into cache_aware's imbalance check; (b) power_of_two as balance-only baseline.
