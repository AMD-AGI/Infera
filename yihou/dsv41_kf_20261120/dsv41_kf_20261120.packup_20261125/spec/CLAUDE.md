# TASK (2026-11-20, REVISED 09:45Z) — DSv4.1-Flash Infera+vLLM PD profile (P and D) -> hot ops -> mHC (P+D) workset -> KernelForge

Kernel teammate of the DSv4.1 PD project. Mission (MUST, re-read every 10 min): `mission.md` (this dir). Context: `HANDOFF.md`
(incl. REVISION section). Colocated R2 is only an optional reference now.

1. Profile a PD deployment (Infera router + vLLM P/D workers, Mooncake) of DSv4.1-Flash on MI355X under AgentX, BOTH roles,
   with the Muse calibrated-profiler method: hot-op tables per role (% GPU kernel time, shapes, token stats per step,
   graph mode per profile). Deliverable `results/hot_ops.md`; show where mHC ranks.
2. Optimise mHC on BOTH prefill and decode token regimes: workset from live shapes (`workset/`) -> Hyperloom KernelForge
   (skill agent-sys-kernel-forge, AKLR KB mandatory) -> vLLM integration plan.

## Status / plan (update as work moves)
- 09:10Z research done (prior-work report sent). Pool request r-1120170934-01b1 (openai batch x1, 14 h, job 36809 PENDING).
- Kit: `pd/` = port of llying's Infera+vLLM stack (pd_run_v3 layout: NP prefill DP2 + ND decode DP2 engines, Rust kv-aware
  router, Mooncake per-GPU NIC, image 9c1d45c2), entry `pd/scripts/pd_profile.sh` (AgentX fast, unscored, windows at
  +WINDOW_AT_S, then AgentX stopped). Stage: `scripts/stage_pd.sh` -> /perf_apps/yihou/dsv41_kf_20261120/pd.
  Profiler: `scripts/calib/` (hook ported to vLLM GPUModelRunner; node/kf_build.sh, kf_smoke.sh; analysis/vllm_table.py).
- Plan: P1 node: copy prebuilt SDK (calib-build-a1619 on NFS) to node-local, 1-GPU smoke -> P2 profile A: 2P2D, decode DP2
  CUDA graphs + golden 3.51 (if it stalls -> block acceptance), c768-ish -> P3 profile B: decode eager (graph-mode contrast)
  -> P4 hot_ops.md -> P5 mHC workset (prefill + decode regimes) -> P6 Forge.
- llying facts: DP4 decode + golden + graphs stalls; eager OK (43x 291,400); TP4 graphs OK (43t). DP2 decode engines
  (pd_run_v3) never run by him. Record graph mode + per-step token/accept stats per profile (leader request).
- FALLBACK (leader poll #75, adopted): if decode DP2 stalls or fails warmup, switch to llying's proven layouts (43x: decode
  DP4 eager golden; 43t: decode TP4 graphs) — do not debug the DP2 layout; profiling is the goal.
- Before the workset: re-read the mHC dispatch in 9c1d45c2 (source/vllm-9c1d45c2 = image source) and confirm the kernel
  names from the live trace (the 60bd6dd2 facts below are for the colocated image).

- 11-22 04:40Z RE-PLAN (user via pool manager): openai has no capacity -> crusoe. oai/agentx slots taken (leader, muse) ->
  burst-p2 request r-1122123701-48e4 (8 h, preemptible). Kit is cluster-aware (pd/scripts/env.sh): crusoe = Mooncake TCP, no RDMA
  container setup (leader: RDMA setup -> Triton Code 209 at warmup on crusoe), model /shared_nfs/models, node-local
  /mnt/m2m_nobackup/yihou, leader's prebuilt agentx venv + hf_home RO. Staged: scripts/stage_crusoe.sh -> /shared_nfs/yihou/dsv41_kf_20261120.
  Launch: scripts/cru_launch_profile.sh JOB TAG STOP_BY. crusoe idle rule: GPUs busy within 30 min of grant; answer pings.
- Session stalls: 11-20 10:00Z-11-21 03:45Z and 11-21 13:43Z-11-22 04:30Z (permission prompts / no wakeups); both openai
  requests expired un-granted.

- 11-22 10:05Z DONE: results/hot_ops.md (PD prefill kfp-a2 + colocated decode proxy kfp-b, user choice). mHC not hot:
  prefill 4.5% (#7 bucket), decode 2.4% (#6). Live mHC shapes: results/mhc_shapes_kfp-b/ (decode T 174-384; prefill 16384).
- NOW: mHC workset via e2e-flow build_workset method (agent_sys/examples/llm_e2e_performance_optimization/e2e-flow/assets/
  build_workset.task: scaffold.py + package harness, never edit the harness). Ops: rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm
  (bf16) and _mxfp8; reference = vllm kernels/mhc/torch.py (post + pre_delayed) + rms_norm + mxfp8_e4m3_quantize; real hc weights
  from the checkpoint (layers.N.hc_{attn,ffn}_{fn,scale,base}); eps: rms_norm_eps 1e-20, hc_eps 1e-6, post_alpha 2.0, sinkhorn 20.
  GPU steps (ref==prod, baseline timing) batched into one short crusoe burst; Forge machine to be agreed with the user.

- 11-23: workset done + validated on gfx950 (workset/mhc_ws, results/workset_validation_ws2-11230449). Forge started on crusoe
  305442 04:52Z, idle-released 05:22Z after iter 1 (agent-paced rounds vs crusoe 30-min idle rule). State in
  /perf_apps/yihou/dsv41_kf_20261120/forge_cru; resume with scripts/forge/oai_forge_launch.sh resume 6 0:mhc_seam_bf16_decode
  1:mhc_seam_bf16_prefill, fresh for mxfp8 on 2,3. Waiting for openai r-1123141636-dc33 (openai login down).

## Key facts (first-hand unless marked)
- Image `vllm/vllm-openai-rocm:nightly-60bd6dd2...@sha256:67a3a0fb...` = vLLM commit 60bd6dd2 (2026-11-16), ROCm 10
  (`rocm100` tag, leader environment.md), aiter 0.1.29. Source for code reads: `source/vllm-60bd6dd2/` (sparse clone).
- mHC path on ROCm (code read @60bd6dd2): `models/deepseek_v41/amd/model.py` uses `MHCPreDelayedOp`/`MHCPostOp`;
  fused seam = aiter HIP Mega-MHC (`aiter.ops.mega_mhc.mega_mhc`, one launch: post + gate proj + Sinkhorn + RMSNorm,
  optional MXFP8 output) or Triton `mhc_fused_post_pre_delayed_rmsnorm` fallback (`mhc_fused_post_pre_delayed_prefers_unfused`).
  Overlap aux stream only for <=128 tokens (`MHC_OVERLAP_MAX_TOKENS`, amd/mhc.py). hidden 5120, hc_mult 4, sinkhorn 20.
- vLLM V1 runner: `vllm/v1/worker/gpu/model_runner.py` GPUModelRunner.execute_model (forward) / sample_tokens (sampling
  + DSpark `speculator.propose`). TP1 x DP2 -> 2 engine processes with forwards.
- Muse method: `/home/yihou/dev/git/infera.muse/yihou/muse_agentx_opt_20261027/research/calib_profiler/` (STUDY.md,
  hook/sitecustomize.py, analysis/calib_table.py, staged fork source stage/rocprof-sdk-src.tar.gz @ae7c95f4 v35).
  Team validated the fork on SGLang TP4 DSv4.1-Flash, ROCm 10. json-tool + window hook; graph replays attributed.
- Leader kit (READ-ONLY, copy): `../dsv41_vllm_pd_20261119/scripts/kit`, config `configs/r2-dp2-umbp-c384.env`, gotchas
  `../dsv41_vllm_pd_20261119.packup_20261120/notes.md`. AgentX venv/hf_home/stage under /perf_apps/yihou/dsv41_vllm_pd_20261119 (RO reuse).
- mHC prior work: AKLR PR #88 (hidden 5120 Triton, sglang only); `../dsv41_vllm_pd_20261119/research/aklr_mhc.md`.

## Names / paths
Containers `yihou-dsv41kf-*`; NFS `/perf_apps/yihou/dsv41_kf_20261120`; node-local `/data/yihou/dsv41_kf_20261120`.
Status line to leader: append-only `../dsv41_vllm_pd_20261119/coordination/kf_status.md`.
Hyperloom key `.secrets/hyperloom_api_key` — never print/log/commit.

## Core principles
- Profiling runs are UNSCORED (never score with the profiler env). One variable at a time. Prove knobs from the live process.
- Delete only paths containing yihou, named literally; no recursive delete with a variable target. Docker only.
- Suspend, don't conclude: hot-op claims cite the trace table; mark [F]/[A]/[I].
- Crons: mission 10 min, leader poll 20 min (coordination/team-polls.md), watchdog 10 min while serving.
- English in files, Chinese to the user. Commits `git commit -s`, only this workspace, never .secrets/.
- 11-24 14:26Z user: request every available node. crusoe r-1124222612-e32f (burst-p2 x1, 8 h) filed beside openai dc33.
  On a crusoe grant: GPU0,1 `cru_forge_launch.sh resume 6 0:mhc_seam_bf16_decode 1:mhc_seam_bf16_prefill`;
  GPUs 4-7 `gpuburn.sh crusoe:<job> start 4,5,6,7` (gpu-burn skill) so the node is never idle; stop burn + release at end.
- 11-24 14:40Z RUNNING: 309219 (burst, v3-012) GPU0 bf16_decode + GPU1 bf16_prefill (resumed iter 2); 309224 (oai, v3-222)
  GPU0 mxfp8_decode + GPU1 mxfp8_prefill (moved across nodes via `cru_forge_launch.sh auto` = resume from NFS run_state);
  GPUs 4-7 of both = gpu-burn. agentx r-1124222832-26c9 pending. Watchdog cron 10 min.
- 11-24 15:00Z user node policy: one node whenever possible. Holding any crusoe oai/agentx node -> all 4 Forge campaigns on it
  (GPU0-3 Forge, 4-7 gpu-burn), nothing else. ONLY when on burst QOS: hold two burst nodes, 2 campaigns each; if one is lost,
  migrate its 2 campaigns to the other (cru_forge_launch.sh auto) and request a new burst node. Priority (user): dsv4.1-flash
  e2e (infera-dsv41-0a) + kf are top; others should yield oai/agentx; e2e borrows my node when it has new work.
  Resume only works once the baseline was measured (else move forge_experiments aside -> fresh).
- 11-24 15:25Z user crusoe rule with e2e session infera-dsv41-0a: kf has priority; once kf's need is met 0a may hold any node
  on any QOS. kf loses node -> re-request, wait 1 h; still none -> ask 0a to finish its current round and hand one node over
  (pool lend), 0a re-submits for itself.
- 11-24 15:30Z user: for kf, prefer crusoe nodes over the DCCS openai nodes (overrides mission.md item 4 "prefer openai").
- 11-24 15:10Z gpu-burn skill v2 (timed experiments, containers yihou-gpu-stress-*): on crusoe it MUST get
  GPU_STRESS_SCRATCH_DIR=/mnt/m2m_nobackup/yihou/gpu-stress-scratch (mkdir on the node first); without it the --read-only
  container has no writable /tmp and torch import dies (dill tempfile.gettempdir FileNotFoundError). Start with
  --duration up to the job end; reports under /home/yihou/.local/state/yihou-gpu-stress/<host>/ (crusoe NFS home).
- 11-24 17:19Z Forge RESTARTED (all 4 fresh, 4.5 h, 309224 GPU0-3): first campaigns invalid — workset outside the engine,
  so forge_driver.py timed the baseline (needs engine/.infera_forge_workset; see prep_campaign.sh). Old state in
  forge/runs_invalid_driver_20261124/. Earlier "1.02x" KEEPs were noise.
- 11-24 21:55Z Forge round 2 DONE (all rc=0), node released. Finals (independent workset re-measure, all correctness pass):
  bf16_decode 3da442a, bf16_prefill 7473ad4, mxfp8_decode 8d6fb62, mxfp8_prefill 7c324b6; results/verify_*_20261124/.
  CAVEAT: speedups vs the workset baseline include the workset's own output-pack copy (vLLM has none); only bf16 has a
  zero-copy anchor (warm start). Open: rebase workset baseline to zero-copy (asked user), integration plan, e2e A/B.
- 11-25 05:10Z user chose: rebase workset to zero-copy + Forge round 3. workset/mhc_ws2 (make_workset.baseline_source ->
  build/baseline_zero_copy.py.txt = Forge cf4839e, no kernel change) staged to crusoe forge/ws (old ws/runs kept as
  ws_v1_packed_20261124, runs_round2_20261124). Requests oai/agentx/burst filed; on the first grant: cru_workset_run.sh
  (baseline validation) -> cru_forge_launch.sh fresh 0-3 + gpu-burn 4-7; release the extra requests per node policy.
  Also asked: (a) packup all experiments, (b) add the "timed region is not the kernel" trap to the infera KB task.
- 11-25 07:43Z round 3 restarted on 310862 (v3-001) with prior-round briefs (forge/prior/program_<op>.md, --program-md-file
  on fresh runs). Forge's experience KB did not warm-start round 3: the kernel key became "pack_tail" (first Triton
  kernel in the zero-copy baseline) instead of "mega_mhc". v3-246 (310683) degraded ~05:33Z (GPUs ~400x slower), excluded.
- 11-25 08:35Z round 3 on v3-140 (311081), burn on 6-7 only. v3-001 (310862) degraded 08:27Z like v3-246 (cause unknown,
  clocks ~2400 MHz, not a throttle). Concurrent fresh starts gave wrong baselines (bf16_d 0.0455 vs 0.017; prefill
  0.33/0.35 vs 0.19/0.23 ms); restarted those alone -> correct. cru_forge_launch.sh now waits for each baseline.

## RESUME POINT (2026-11-25 09:05Z, session restart requested by the user)
- Node: crusoe oai job 311081 (crsuse2-m2m-v3-140), request r-1125130539-4fea, until 12:05Z. Burn gemm_bf16 on GPUs 6-7
  (healthy ~85 ops/s @1400 W; reports /home/yihou/.local/state/yihou-gpu-stress/crsuse2-m2m-v3-140/). Excluded v3-246,
  v3-001 (all-GPU ~400x slowdown, cause unknown).
- Forge round 3 (zero-copy workset ws4 + prior briefs forge/prior/program_<op>.md), state /shared_nfs/yihou/dsv41_kf_20261120/forge/runs/:
  GPU0 mxfp8_decode + GPU2 bf16_decode started 08:36Z (2.8 h); GPU3 bf16_prefill 08:43Z, GPU1 mxfp8_prefill 08:47Z (2.6 h).
  Anchors checked OK: 0.0192 / 0.017 / 0.1902 / 0.2322 ms. At 09:05Z: bf16_d iter 1 (1.000x), others in analysis.
- Crons to recreate after restart: mission re-read 10 min; leader poll :07/:27/:47; forge watchdog 10 min (node health =
  burn ops/s; anchors vs ws4 validation; on campaign end -> cru_verify_impl.sh one op per tag, stop burn
  `gpuburn.sh crusoe:311081 stop all`, release r-1125130539-4fea before 12:05Z).
- Then: compare finals vs zero-copy validation (results/workset_validation_zc_ws4_v3001-11250645), report kernel-only gains,
  next = vLLM integration plan + e2e A/B. Pack-up: dsv41_kf_20261120.packup_20261125/ (update with round 3 at the end).
- KB PRs open: dorado269/infera_knowledge #10 (timed region / driver layout traps), #11 (concurrent-start anchor trap).
- 11-25 ~11:50Z user: round-3 gains not enough -> continue Forge, target >= 2x (kernel-only, i.e. vs baseline without the
  harness tail). Machine priority REVERSED: e2e (infera-dsv41-09 / 0a) first; kf requests crusoe only when e2e's needs are
  met and hands a node over after its current round when e2e asks.
- 11-25 15:58Z mHC round 4 CLOSED on user wrap-up (.stop 15:13Z, all rc=0); finals bf16_d 1fcd9fd, mxfp8_d 1d58a52, bf16_p 444f153, mxfp8_p 005083d — results/r4fin_20261125/SUMMARY.md (kernel-only decode 1.12-1.29x, live prefill ~1.00x; all four also edit harness run()). Burn stopped, 311461 released, forge watchdog cron deleted. Hand-off: research/mhc_vllm_integration_plan.md. NOW: idle, waiting for e2e (infera-dsv41-09) to assign the next hot op for Forge.
