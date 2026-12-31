385: ## 1j. s9 (s7b + Python router round-robin, no tokenize) = 36,923 tok/s/GPU, best so far
386: 
387: | | s7b | s8 (4 API servers) | **s9 (round-robin)** | sglang |
388: |---|---|---|---|---|
389: | tok/s/GPU | 30,091 | 31,384 | **36,923** | 53,351 |
390: | req/s | 2.511 | 2.609 | 3.001 | 3.469 |
391: | Completed / dropped | 4,593 / 5 | 4,770 / 6 | 5,489 / 3 | 12,582 / 1 (3600 s) |
392: | Interactivity p50 / p90 | 59.4 / 42.3 | 57.7 / 43.4 | 52.2 / 42.0 | 69.9 / 60.8 |
393: | TTFT p50 / p90 / mean (s) | 28.5 / 41.8 / 26.3 | 23.9 / 42.7 / 24.3 | **6.79 / 31.8 / 12.4** | 4.20 / 9.23 / 5.65 |
394: 
395: - Router `/metrics` responds in about 15 ms (s8 > 60 s). The prefill segment measured by the router: p50 3.37 s (s8 14.6 s), mean 13.5 s; router TTFT p50 7.8 s, mean 19.7 s (`results/s9/ttft_breakdown.txt`).
396: - New queueing point: **decode engine mean queueing 6.3 s** (s8 0.5 s) — round-robin ignores load, so long-context requests are unevenly distributed across the decode ranks; prefill engine queueing 3.9 s.
397: - Hit rate unchanged (about 5% computed fresh during the measurement period). Throughput is 69% of sglang's.
398: - **s10 (Rust router + serial vLLM Mooncake, kv-aware with the same parameters as sglang) = 36,265 tok/s/GPU**, 2% from s9 (within variation); TTFT p50 / p90 / mean
399:   6.02 / 23.2 / 11.3 s (better tail than s9), interactivity 49.9 / 35.8, 5,401 / 6; router CPU about 24%, `/metrics` about 10 ms. The router is no longer the bottleneck.
400: - **Correction**: s10 picks the decode rank by load, yet decode engine mean queueing is still 5.08 s (s9 6.3 s), so decode queueing is not caused by round-robin imbalance.
401:   Candidates: vLLM counts waiting for Mooncake to pull KV (about 100k tokens, about 5 GB / request) as queueing; the decode EngineCore main thread at about 99% CPU; the single decode API server's
402:   busiest thread at 91%. s11 first tests front-end scaling (4 API servers + renderer 8 threads).
403: 
404: ## 1i. Correction: the bulk of TTFT is in the Infera Python router, not in the vLLM API server
405: 
406: - During the s8 measurement (s7b + 4 API servers each for P / D): all 4 P API servers were idle in the py-spy samples; the router's `/metrics` did not respond for 60 s, while P's
407:   `/metrics` and `/health` returned within milliseconds; the router process at 100% of one core.
408: - Router profile (py-spy run from a sidecar container `--pid=container:vpd-router --cap-add SYS_PTRACE`, 20 s, `results/s8-router-profile/`): **87% in
409:   `tokenizer.encode`**, call chain `KvEventAwarePolicy.pick_targets` → `BlockHasher.hash_for` → `token_ids_for`: to compute the prefix block hashes, the kv-aware policy
410:   tokenizes each prompt of about 110k tokens synchronously in the event loop, blocking the whole router. The 22.8 s "prefill segment" measured by the router in s7b is mainly the router's own queueing.
411: - The judgment in 1h that "the single API server is the queue" does not hold. s8 (4 API servers) = **31,384 tok/s/GPU** (s7b 30,091, +4.3%), TTFT p50 23.9 s (s7b 28.5),
412:   interactivity 57.7 / 43.4, 4,770 / 6; the API server is not the bottleneck, and this 4% can be seen as the magnitude of run-to-run variation for the same config (plus a small gain).
413: - The sglang recipe uses the Rust router (multithreaded) and does not have this problem. P4D4 has only one prefill; kv-aware is used only to pick the decode DP rank.
414: - s9 = s7b + router policy `round-robin` (no tokenize; decode ranks rotate, ignoring load). `pd1_up.sh` adds `ROUTER_POLICY_ARGS`, and the router container gets `SYS_PTRACE`.
415:   The first s9 router start failed (`--router-tokenizer-path` is a required router argument, and I had removed it along with the others); at 05:26 the router was restarted manually with the same arguments plus the tokenizer path,
416:   without restarting the engines, and scored after the smoke test passed (the router arguments recorded in `engine-config.env` are therefore incomplete; this entry is authoritative). `pd1_up.sh` now always passes the tokenizer path
417:   and fails immediately when the router container exits.
418: - s10 = s7b + **Rust router** (the router used by the sglang recipe, tokenizing in Rust) + serial vLLM Mooncake: the Rust router originally had a serial path only for ATOM;
419:   this time a vLLM serial path for `INFERA_VLLM_MOONCAKE_SERIAL=1` was added (`rust/router/src/disagg.rs::vllm_serial_pull`, sharing `serial_decode` with ATOM),
420:   and the new binary is mounted over `/usr/local/bin/infera-router` (`pd1_up.sh` adds `ROUTER_MOUNT_EXTRA`).
421: - Router file descriptors (1g): in s8 they fluctuated between 1,150 and 1,470; this is not a leak but the connection-count peak (AIPerf long-lived connections + per-request P / D connections); the required limit is the connection peak.
