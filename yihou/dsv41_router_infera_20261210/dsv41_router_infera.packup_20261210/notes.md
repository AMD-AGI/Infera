# Notes — fixes, incidents, gotchas (what / why / how / context)

## Fixes needed to bring Infera up (part of the reproduction)
1. **--advertise-host must be routable.** What: infera.engine.sglang preflight refuses `127.0.0.1` ("disaggregated worker must advertise a
   routable host for cross-node KV transfer", logs_excerpt/inf1_p0_preflight_failure.txt). How: lib7rt sets `PD_ADV_IP` = source IP of
   `ip route get 1.1.1.1` (10.235.192.54). Context: inf1 died 15 s after start (07:56Z).
2. **INFERA_DEFAULT_KV_FP8=0.** What: the wrapper logs "infera default: kv_cache_dtype=fp8_e4m3" unless told otherwise. Why: keeps the
   engine's own KV dtype default so the engines match the old-gateway arm / E1b. How: engine env in infera mode.
3. **INFERA_ENGINE_READY_TIMEOUT=3600** (wrapper default 1800 s; cold JIT can exceed it). Precaution, not observed failing.
4. The wrapper also always adds `--enable-metrics`, `--enable-custom-logit-processor` and `--kv-events-config` to the sglang argv
   (worker.py); these are the only engine-side differences between the arms.

## Router behaviour on DSv4.1 (0.3.4)
- `--router-tokenize on` is inert: fallback reason `native_encoder` for every request. The #262 token cache does not apply to the DSv4
  encoder (config.rs doc).
- Render parity 0: engine prompt `[0, 128799 <｜System｜>, "Reason", "ing", " Eff"...]` (SGLANG_DSV41_REASONING_EFFORT=high) vs router
  `[0, 128803 <｜User｜>, ...]`; encoding_dsv4.rs does not port the reasoning-effort prefix. kv-aware routes on load only.
- Per-tenant cap question: no cap in the KV index (mirrors engine events); session map 65,536 bindings, TTL 3600 s; neither was hit
  (0 "capacity reached", 0 expired).
- OPEN (lead, 12-10): new-session placement without prefix scoring explains the -3.6% and the TTFT tail (analysis/). Test = paired A/B
  with render parity restored, or a router fix; not run (no engine-env / Infera-code changes allowed in this task).

## Incidents
1. **Idle node 07:56Z -> 14:41Z (~6.7 h)**, n01-29 job 38001. inf1 died at startup (fix 1); my exit-on-marker waiters fired but I did not
   act until the lead's status check. Lesson: act on every waiter fire in the same turn; chain the next arm; schedule wakeups.
2. **Waiter false fire**: waiter.sh first grepped the shared chain log and matched the previous run's "done" line; fixed to match
   `go_rt: done <tag>` only.
3. **ssh-started drivers killed**: 16:45:36Z `38001.extern COMPLETED` (pam_slurm_adopt denied ssh while the job ran); the inf1c driver
   started over ssh died at bring-up, its containers stayed. Stopped them through `srun --jobid 38001 --overlap`, relaunched inf1c2 via
   srun (launch_arm_srun.sh).
4. **Preemption 16:51Z**: job 38001 requeued; **left on n01-29**: `yihou-dsv41rt-rt10-n0129-inf1c2-{etcd,p0,p1,d0}` (engines in init,
   GPUs 0-7). Unreachable; escalated by the lead to the user/pool. Rule since: drivers only under the job's srun step via
   srun_wrap.sh (trap docker-stops `yihou-dsv41rt-<tag>*` on exit/TERM).

## Gotchas
- Model staging line in the chain log took 34 s although the node had 0 shards at 07:52Z; size check passed (not investigated).
- launch_arm.sh over ssh can hang the local shell (fixed: `timeout 30 ssh -n`).
- run_point FAST mode allows a used server, so POINTS="768 896 1024" runs back to back on one service.

## Logs
Not packed (size): router.log (24-29 MB), server.log per engine, aiperf_artifacts (~1 GB per point). They remain at
`/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/rt10-n0129-{inf1,inf1b,e1bsgl,inf1c2}{,-c768}/`. Excerpts in logs_excerpt/.

## Addendum 2026-12-13: later attempts (no new score)
- **inf1c3, n01-33, job 38001 (regrant 2026-12-11 23:55Z).** Same Infera flags, POINTS "768 896 1024", launched via launch_arm_srun.sh
  (srun --overlap + srun_wrap.sh) 23:56:56Z; router + smoke OK 00:05:28Z; warmup done 00:32:12Z. 00:42:18Z "STEP 38001.0 ... CANCELLED
  ... DUE to SIGNAL Terminated" (preemption); "00:43:27Z srun_wrap: cleanup done" (logs_excerpt/srun_n0133_inf1c3.log). The stop rc
  was not logged in that version, so the stops are not proven.
  UNOFFICIAL partial c768 (NOT a score): 12,218 profiling records over 635 s -> ~302,463 tok/s/GPU, TTFT p50 1.56 / p90 3.75 s
  (analysis/partial.py; the same script on inf1b's full file gives 325,579 = its official score; a half window is not comparable).
  results/inf1c3_partial/.
- **srun_wrap.sh change** (after inf1c3): parallel `docker stop -t 20` per container with `rc=` logged, wait on the stop PIDs only,
  then a "still running after cleanup: [...]" line. Local dry test ran the trap; the stop path itself was not exercised (dummy
  containers failed to start).
- **Missed grant, 2026-12-12:** 38001 failed verification on n10-29 (foreign container) -> job 38330 granted on n06-25 at 02:00:41Z;
  my waiter fired but this session did not process it; node idle until the request was released at 04:44Z. Nothing of mine started
  there. c896 / c1024 not measured. Router line paused by the lead pending the user's decision on the PR (no new requests).

## Addendum 2026-12-14: InferenceX PR #5589 and its CI
- PR https://github.com/SemiAnalysisAI/InferenceX/pull/5589 opened 2026-12-13 (branch amd/dsv41flash-mi355x-infera-router-0.3.4);
  #5345 and #5331 closed with "Superseded by #5589"; label full-sweep-fail-fast.
- Canary failure 1, run 49062845021 (slurm 57241, head 281d6cde): 210/210 warmup requests 503
  `no active worker for model="deepseek-ai/DeepSeek-V4.1-Flash"` (results/ci5589/run49062845021_errors.txt). srtctl's default
  served name is the checkpoint dir name `DeepSeek-V4.1-Flash`; infera-router matches model names exactly (the old gateway ignores
  them). Fix fe0f660c: `served-model-name: deepseek-ai/DeepSeek-V4.1-Flash` in the engine args.
- Canary failure 2, run 49083567384 attempt 1 (slurm 57260, head fe0f660c): infera_router_0 exit 1, resolve_tokenizer_path ->
  snapshot_download HfHubHTTPError 429 (Hub API quota). The lead re-ran the failed jobs unchanged (shared quota; #5485 uses the
  same path). My later fix 7519f934 (router frontend.env HF_HOME=/hf_hub_cache, HF_HUB_CACHE, HF_HUB_OFFLINE=1) was pushed
  2026-12-14 03:46Z, after the green attempt 3, and started sweep 49207661770; keep/revert is the lead's call.
- Failure 3, run 49083567384 attempt 2 (lead's diagnosis): warmup aborted on 3 long-ISL requests (345k/344k/444k tokens) that ended
  after 802-951 s with HTTP 200 but no `content` (aiperf InvalidInferenceResultError "only usage/metadata"); hypothesis (lead,
  unverified): reasoning-only output with reasoning-parser auto + SGLANG_DEFAULT_THINKING=1. Attempt 3 passed unchanged.
  results/ci5589/run49083567384a2_failures.jsonl.
- CI result, run 49083567384 attempt 3 (head fe0f660c), mi355x-amds; numbers as relayed by the lead (not re-read by me):
  c768 297,895 tok/s/GPU (cache hit overall 0.532, TTFT p50 12.6 s, TPOT p50 14.9 ms); c896 278,676 (0.523, 19.0 s, 14.1 ms);
  c1024 272,613 (0.525, 22.8 s, 14.0 ms). Unofficial run https://inferencex.semianalysis.com/inference?unofficialRun=49083567384.
  c1024 AgentX eval passed.
- CI router log (run 49062845021): render probe VERIFIED ("matched on 5 probe bodies", tool_dump=client_order) and KV events
  subscribed, unlike the local parity 0 (results/ci5589/run49062845021_router_excerpt.txt). Why they differ: not established.
- Cache-hit metric: InferenceX overall_cache_hit_rate = sum(sglang:cached_tokens)/sum(sglang:prompt_tokens) over the 3 metric URLs
  in the aiperf window (infx/results/agentic/backends/sglang.py:47-74). Local: inf1b 0.579 gpu / 0.636 overall, e1bsgl 0.872 / 0.956;
  the engines' cumulative counters at run end are close (each prefill ~0.91 in both; D 3195/3522M vs 3310/3630M). The window
  metric's prompt denominator differs (~9.65B vs ~6.65B); cause not established. OPEN.
