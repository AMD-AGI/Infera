# DSv4.1-Flash SGLang PD on Infera Rust router (router teammate of infera-dsv41-09) — log

Task (lead brief, user 2026-12-10): (1) reach ~old-gateway-best throughput (E1b 339,481.3 tok/s/GPU c768) with the Infera
Rust router (PyPI amd-infera==0.3.4), router-tokenize on + #262 token prefix cache; openai nodes via the pool only.
(2) close the previous DSv4.1 InferenceX PR, open a new "sglang + infera router ~300k" PR modelled on #5345 + #5485, trigger CI.
PR bar >= ~300K. Mandatory: P --enable-hierarchical-cache --hicache-ratio 1.5; c768.

## Log
- 2026-12-10 ~02:00Z: workspace created. "Previous PR" = #5345 (SemiAnalysisAI branch yihou/mi355x-dsv41flash-sglang-release-pd-c768;
  router sglang-router cache_aware + max-tree-size 1073741824; label full-sweep-fail-fast; CI c512 canary SUCCESS, c768 FAILURE,
  c1024 cancelled, run 47032866562). #5331 = sticky router, draft, not the tree-size PR -> stays open.
  5485 triggers its sweep with the PR label full-sweep-fail-fast (GLM "tag" = Infera release tag v0.3.4, not an InferenceX tag).
- 2026-12-10 ~02:01Z: pool request r-1210100048-baf0 (openai batch x1, 14 h, notify router).
- 2026-12-10 ~02:05-02:25Z prep (first-hand reads):
  - E1b = packup_20261201 scripts/e1 (go_oai_nk + lib6), 11-11 image, GEM + e1 Engram GTT overlay, SIM acc 3.51, real engine cmds in
    results/e1b_c768/cfg. 5345 CI c768 job died of "runner received a shutdown signal" (infra), c512 canary passed (ci5345/c768.log).
  - Infera 0.3.4 (git archive v0.3.4 -> src_v034/): router workers come only from etcd/k8s discovery, so engines must start as
    `python3 -m infera.engine.sglang` (adds --enable-custom-logit-processor, --kv-events-config, KV plane on prefill).
    Old 2^26 cap analogue: none in the KV index (mirrors engine KV events); session affinity map MAX_SESSIONS=65536 bindings,
    TTL 3600 s (session_affinity.rs:15); token prefix cache 2048 MB default, and "the DeepSeek-V4 and tiktoken encoders do not use it"
    (config.rs kv_token_cache_mb doc) -> #262 cache likely inert for DSv4.1 [read, unverified on a run]. DSv4 prompts rendered by
    encoding_dsv4.rs in "chat" mode; engine runs SGLANG_DEFAULT_THINKING=1 -> render parity must be checked on the node.
  - Wheel amd_infera-0.3.4 sha256 b06eb07e..., nats_py-2.16.0 aeb1ff12...; installs + CLI OK in an 11-19 sglang image (a16-19).
  - Kit: scripts/go_rt.sh + s3_pd_2p1d4_7rt.sh + s3_pd_lib7rt.sh (lib6 + PD_ROUTER=sgl|infera) + kit/run_point.sh copy;
    launch_arm.sh arms e1bsgl (baseline) / inf1. Both arms on one derived image (11-11 + amd-infera 0.3.4). Client sends
    X-Session-ID = correlation id in both arms.
  - Plan: inf1 first (bring-up risk surfaces early), then e1bsgl same node, then debug arms one variable at a time.
- 2026-12-10 ~02:35Z lead/user update: close BOTH #5345 and #5331 once the new PR is open (no further ask needed). After a reasonable
  Infera c768, also c896 and c1024 on the same stack back to back (POINTS="768 896 1024" on one service; run_point per point);
  report tok/s/GPU, TTFT, TPOT each. go_rt.sh/launch_arm.sh take POINTS.
- 2026-12-10 INCIDENT: node n01-29 (job 38001, granted ~07:50Z) idle 07:56Z -> 14:41Z (~6.7 h). inf1 died at startup 07:56Z (infera
  preflight: advertise host 127.0.0.1 refused); my waiters fired but I did not act until the lead's status check. Lesson: process every
  waiter notification at once; chain the next arm automatically after each run.
- 2026-12-10 14:41Z inf1b launched (fixes: --advertise-host 10.235.192.54 = node IP; INFERA_DEFAULT_KV_FP8=0 because the wrapper
  otherwise forces kv fp8_e4m3). Engines healthy 14:45:37/39Z, router workers [decode prefill prefill] 14:46:32Z, smoke OK.
  [FH] router render probe: parity 0 on all 3 workers ("plain: diverges at token 1 of 37 (router [0,128803,...] vs engine
  [0,128799,...])"); infera_router_tokenize_forward_total{decision="fallback",reason="native_encoder"} -> on DSv4.1 with 0.3.4:
  --router-tokenize forwards nothing (native DSv4 encoder path), kv-aware prefix hashing misses (load-only), only session affinity
  gives prefill affinity. Cause of the divergence at token 1: not established (candidate: engine env SGLANG_DSV41_REASONING_EFFORT=high
  preamble; encoding_dsv4.rs says the reasoning_effort prefix is not ported) [H].
- 14:47Z pool request extended to 21:17Z (job 38001 slurm end 21:50Z). Chain: inf1b -> e1bsgl -> best arm POINTS="768 896 1024".
- 2026-12-10 15:35Z [FH] inf1b c768 FAST = 325,578.5 tok/s/GPU (contract_ok, 25,191/26,774 ok, 6 err), qps 20.51, ISL 126.2k,
  OSL 938, TTFT p50 1.64 s / p90 3.32 s, ITL p50 17.95 / p90 19.46 ms, intvty p90 51.4. P hit whole run (incl. warmup, both P) 0.910
  (P0 host share 8.2%). Reference (n06-33, 12-02, same counters): E1b 339,481.3, hit 0.9125, TTFT p90 2.46; E1 329,793.7.
  Router: session prefill selected/hits counted; render parity 0. e1bsgl chained, launched 15:38:17Z.
- 2026-12-10 16:33Z [FH] e1bsgl (same node n01-29, old gateway E1b flags) c768 FAST = 337,706.9 tok/s/GPU, contract_ok, 26,465 ok / 5 err,
  qps 21.55, TTFT p50 1.61 / p90 2.45 s, ITL p50 18.15 / p90 19.73 ms, intvty p90 50.7, P hit 0.9126 (host 8.6%).
  inf1b vs e1bsgl: -3.6% tok/s, P hit 0.9101 vs 0.9126, TTFT p90 3.32 vs 2.45 s. Cause of the gap not established.
- 16:35Z chained inf1c (POINTS 768 896 1024) launched by ssh; 16:45:36Z 38001.extern COMPLETED -> ssh denied, ssh-started driver killed.
  16:50Z stopped its containers via srun --overlap, relaunched inf1c2 via srun (launch_arm_srun.sh). 16:51Z job 38001 preempted+requeued
  (PENDING). LEFT on n01-29 (unreachable): yihou-dsv41rt-rt10-n0129-inf1c2-{etcd,p0,p1,d0}. Reported to lead.
- 2026-12-10 ~17:15Z gap analysis inf1b vs e1bsgl [FH, stages.txt 15 s samples + router.log]:
  - last 1200 s before client end, both P: prompt 3175M vs 3288M (-3.4%), hit 0.9560 vs 0.9570, uncached 139.7M vs 141.4M, host share 0.088 vs
    0.087. P queue (steady, mean per rank) P0 20/18 P1 28/30 vs P0 14/11 P1 13/11; D running/rank ~99 vs ~108.
  - router.log session picks: 22,814 reason="hit", 4,132 reason="new", 0 expired/invalid, 0 "capacity reached" -> continuing sessions
    always pinned; new sessions (15%) placed on load only (render parity 0 -> no prefix scoring), the old gateway scores them by prefix.
  - [H, untested] the 0.1-pt hit loss + higher P queue come from new-session placement without prefix scoring. Test needs render parity
    (engine without SGLANG_DSV41_REASONING_EFFORT, which changes the workload) or a router change (encoding_dsv4 reasoning-effort prefix).
- ~17:30Z [FH] TTFT split (analysis/ttft_split.py, profiling phase, first request per X-Correlation-ID = new session): new sessions Infera
  p90 20.55 / p95 52.0 / mean 16.9 s vs old gateway 8.83 / 21.9 / 8.9 s; continuing p90 2.53 vs 2.16. TTFT tail gap concentrated in
  session first turns (placed by load under Infera, by prefix under old gateway). Mechanism not proven. e1bsgl was safe (scored 16:33Z).
- ~17:40Z lead rules: on openai batch nodes start engines only from a script under the job's srun step, with a trap that docker-stops
  our named containers on exit (scripts/srun_wrap.sh via launch_arm_srun.sh). Do not change engine env or Infera code.
  OPEN hypothesis: new-session placement without prefix scoring (render parity 0) explains the Infera -3.6% / TTFT-tail gap.
- 2026-12-11 23:55Z regrant job 38001 on n01-33; request extended to 12-12 04:56Z; inf1c3 (POINTS 768 896 1024) via launch_arm_srun.sh
  23:56:56Z; router up + smoke 00:05:28Z; warmup done 00:32:12Z. 00:42:18Z step cancelled (preemption, requeued); srun_wrap cleanup
  done 00:43:27Z (docker stop loop ran; return codes not logged). Partial c768: 12,218 profiling records, analysis/partial.py ->
  ~302,463 tok/s/GPU over 635 s (UNOFFICIAL; same script reproduces inf1b 325,579 on its full file).
- 2026-12-12 ~00:55Z lead: next grant -> POINTS "896 1024" only, tag inf1c4, srun wrapper; srun_wrap.sh now logs rc per docker stop and
  the list of containers still running after cleanup. PR waits for the user's call.
- INCIDENT 2026-12-12: grant missed. 00:53Z 38001 failed verification on n10-29 (foreign container) -> job 38330; 02:00:41Z granted +
  verified on n06-25; my waiter exited rc=0 at 02:00Z but the session did not process it until 12-13 03:26Z; node idle 02:00Z -> 04:45Z,
  request released at its end (04:56Z set by me). Nothing of mine started on n06-25. Reported to lead 12-13 03:27Z; no request held now.
- 2026-12-13 user decision (via lead): open PR now. Done: InferenceX PR https://github.com/SemiAnalysisAI/InferenceX/pull/5589
  (branch amd/dsv41flash-mi355x-infera-router-0.3.4 @ 281d6cde, signed off, no Co-Authored-By; files: infera-sglang.sh (= #5485),
  recipe dsv41flash/infera-sglang/mi355x-fp4/agentx/disagg-2p1d-hicache-infera034.yaml, master key ...-disagg-infera034 conc 768/896/1024,
  workload.py binding + installer test, changelog). Local checks: ruff check/format OK; infx tests 3941 passed, 3 failed
  (klaud/test_klaud_finished.py, fail identically on clean origin/main = environment); matrix.changed: 1 key, 3 points.
  srt-slurm infera frontend itself sets --advertise-host and INFERA_DEFAULT_KV_FP8=0, so the recipe does not.
  Closed #5345 and #5331 with a comment linking #5589. Label full-sweep-fail-fast applied; Run Sweep 49062845021 pending.
- 2026-12-13 ~07:45Z #5589 canary 57241 FAILED: aiperf warmup 0/210, every request 503
  '{"error":"no active worker for model=\"deepseek-ai/DeepSeek-V4.1-Flash\""}' (ci5589/a16660883181 profile_export.jsonl); workers served
  "DeepSeek-V4.1-Flash" (prefill log --served-model-name DeepSeek-V4.1-Flash = srtctl default = checkpoint dir name; router log
  model=DeepSeek-V4.1-Flash), client sends deepseek-ai/DeepSeek-V4.1-Flash; infera-router matches model names exactly (old sgl gateway
  ignores them). Fix fe0f660c: served-model-name: deepseek-ai/DeepSeek-V4.1-Flash in the engine args anchor (as #5485 sets it).
  Also seen in CI router log: render probe VERIFIED ("matched on 5 probe bodies", variant tool_dump=client_order) and KV events
  subscribed -> unlike the local run, kv-aware prefix scoring is active in CI (why it differs from local parity 0: not established).
  New sweep run 49083567384 in progress; label kept.
- #5589 rerun 49083567384 (slurm 57260) FAILED: infera_router_0 exit 1, resolve_tokenizer_path -> snapshot_download HfHubHTTPError 429
  (Hub api quota). Run 1 router resolved via /root/.cache (router env had no HF_HOME). Fix 7519f934: frontend.env HF_HOME=/hf_hub_cache,
  HF_HUB_CACHE=/hf_hub_cache/hub, HF_HUB_OFFLINE=1 (cache filled by srtctl pre-download, same mount as engines; offline
  snapshot_download verified locally against a cache with refs/main). New sweep run 49207661770.
