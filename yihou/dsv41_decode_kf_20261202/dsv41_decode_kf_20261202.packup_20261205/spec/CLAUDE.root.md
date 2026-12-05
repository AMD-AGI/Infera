# DSv4.1-Flash MI355X: decode kernel optimisation at medium concurrency (SGLang 1.0 nightly PD) -> AKLR

Current task (user, 2026-12-02 ~08:20Z): cut decode TPOT of SGLang PD DeepSeek-V4.1-Flash on MI355X at medium concurrency
(D running/rank < 40; bins 0-20 and 20-40; ISL/OSL capped at P90, above -> original kernels) by >= 2x on the top-4 decode
kernels, aiming at interactivity +50%; final KPI = AKLR submission (later; keep it feasible, focus on performance).
Mission (re-read every 20 min): `yihou/dsv41_decode_kf_20261202/mission.md`. Plan: `yihou/dsv41_decode_kf_20261202/PLAN.md`.

FIRST PRINCIPLE (user 12-02): scope = DECODE TPOT of the PD-disaggregated deployment only; overlays on the D engine only;
P/TTFT/router/throughput are context, not targets. Do nothing unrelated.

## Background
- Baseline (fixed): SGLang 1.0 nightly native image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (5d521f0d2a, aiter
  581579ab), 2P1D, D TP4 DPA4 EP4 DSPARK block 5, AgentX c320 run v226nq = 187,918 tok/s/GPU, ITL p50 9.8 ms, accept ~3.51.
- Shapes: verify rows 6B, draft 5B; only the DSA indexer depends on context L (research/decode_op_shapes.md).
- AKLR (research/aklr_report.md): exact-size dispatch; DSv4 routes gated to sglang 0.5.23; MoE route declines EP.
- Previous task (SGLang PD parity, router finding, KB PR 15): `yihou/dsv41_sglang_pd_20261127/`; old root CLAUDE.md
  `CLAUDE.sglpd-parity.20261202-0820.md.bak`. Prior decode-top4 KF (vLLM, no op reached 2x): `yihou/dsv41_kf_20261120/`.

## Key references
- In-process tools (pinned to the 11-11 image, must be ported): `yihou/inproc_bench_20261125/sglang_inproc/{tool2_perop,tool3_spec_step}`.
- E2E kit: `yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/` (REPRODUCE Part C, scripts/nightly).
- Skills: agent-sys-kernel-forge (AKLR KB = harness/skills/kernel-optimization-book), gemm_retune KB task, gpu-burn,
  machine-pool, pd-agentx-tuning, iterative-debug-loop.

## Core principles
- Agent team: leader polls every 20 min (first sighting record only, intervene next poll); 10-min watchdog during runs.
- Docker only, names `yihou-dsv41-*`. Create/delete only inside yihou dirs; never delete a path without "yihou"; no recursive
  delete with a variable target; kill by PID/PGID only. Crusoe: runtime dirs on /mnt/m2m_nobackup; gpu-burn idle GPUs.
- Clean disk garbage after each round; no files in HOME on nodes. LSP/serena for code. Suspend, don't conclude.
- English in files, Chinese to the user. `git commit -s` only when asked.
