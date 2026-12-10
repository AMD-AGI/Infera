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
